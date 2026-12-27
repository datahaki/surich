// code by jph
package ch.alpine.surich.dql;

import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.RingBuffer;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.los.LossFunction;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.extern.ArgMax;
import ch.alpine.extern.Integers;
import ch.alpine.extern.Serialization;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.mod.SaSample;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.red.FirstPosition;

@ReflectionMarker
public class ReplayLearn {
  public Integer episodeMaxLen = 20;
  public Integer transferEvery = 6;
  public Integer replayUpdates = 2;
  public Integer bufferCapacity = 100;
  public Integer batchSize = 40;

  public class Simulate {
    private final MonteCarloInterface monteCarloInterface;
    private final NetModel netModel;
    private final NetLayer netLayer;
    private final NetOptimizer netOptimizer;
    private final RingBuffer<StepRecord> ringBuffer = new RingBuffer<>(bufferCapacity);
    private NetLayer netTarget;
    private int totalUpdates = 0;

    public Simulate(MonteCarloInterface monteCarloInterface, NetModel netModel, NetOptimizer netOptimizer) {
      this.monteCarloInterface = monteCarloInterface;
      this.netModel = netModel;
      this.netLayer = netModel.netLayer();
      this.netOptimizer = netOptimizer;
      transfer();
    }

    private void transfer() {
      netTarget = Serialization.copy(netLayer);
    }

    public void episode(Tensor s_prev, Scalar p_explore, RandomGenerator random) {
      final Coinflip coinflipExplore = Coinflip.of(p_explore);
      for (int i = 0; i < episodeMaxLen; ++i) {
        if (monteCarloInterface.isTerminal(s_prev))
          break;
        Tensor Qs = netLayer.forward(s_prev);
        Tensor actions = monteCarloInterface.actions(s_prev);
        int argmax = coinflipExplore.tossHead(random) //
            ? random.nextInt(actions.length())
            : ArgMax.of(Qs.extract(0, actions.length()));
        Tensor action = actions.Get(argmax);
        SaSample saSample = monteCarloInterface.saSample(s_prev, action);
        Tensor s_next = saSample.next();
        Scalar reward = saSample.reward();
        // ---
        StepRecord stepRecord = new StepRecord( //
            s_prev, action, reward, s_next, monteCarloInterface.isTerminal(s_next));
        ringBuffer.append(stepRecord);
        s_prev = s_next;
      }
    }

    public void replay(int actions_length, RandomGenerator random) {
      Integers.requireLessEquals(batchSize, ringBuffer.capacity());
      if (batchSize <= ringBuffer.size())
        for (int b = 0; b < replayUpdates; ++b) {
          Tensor xdata = Tensors.reserve(batchSize);
          Tensor targets = Tensors.reserve(batchSize);
          int[] b_action = new int[batchSize];
          StepRecord[] stepRecords = new StepRecord[batchSize];
          // Phase 1: Sample batch and compute all targets BEFORE priming netLayer's batch cache.
          for (int c = 0; c < batchSize; ++c) {
            StepRecord stepRecord = ringBuffer.get(random.nextInt(ringBuffer.size()));
            Tensor prevState = stepRecord.prevState();
            xdata.append(prevState);
            final Tensor actions = monteCarloInterface.actions(prevState);
            b_action[c] = FirstPosition.of(actions, stepRecord.action()).getAsInt();
            Scalar target = stepRecord.reward();
            if (!stepRecord.isTerminal()) {
              // Double DQN: action selection via netLayer, value evaluation via netTarget.
              int bestNext = ArgMax.of(netLayer.forward(stepRecord.nextState()));
              Scalar nextQ = netTarget.forward(stepRecord.nextState()).Get(bestNext);
              target = target.add(nextQ.multiply(monteCarloInterface.gamma()));
            }
            targets.append(target);
            stepRecords[c] = stepRecord;
          }
          // Phase 2: Prime netLayer's forward cache strictly with xdata (s_prev), then backBatch.
          Tensor Y = netLayer.forwardBatch(xdata);
          Tensor predict = Tensors.vector(c -> Y.Get(c, b_action[c]), batchSize);
          LossFunction lossFunction = netModel.lossFunction();
          NetLoss netLoss = lossFunction.computeBatch(predict, targets);
          Tensor factors = netLoss.gradOutput();
          Tensor gradOutput = Tensors.vector( //
              batch -> UnitVector.of(actions_length, b_action[batch]).multiply(factors.Get(batch)), //
              batchSize);
          netLayer.backBatch(gradOutput);
          netOptimizer.update();
          if (++totalUpdates % transferEvery == 0)
            transfer();
        }
    }
  }
}
