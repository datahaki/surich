// code by jph
package ch.alpine.surich.dql;

import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.RingBuffer;
import ch.alpine.cicada.lay.NetChain;
import ch.alpine.cicada.lay.NetChains;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.lay.sca.ElementwiseLayers;
import ch.alpine.cicada.lay.sca.RescaleLayer;
import ch.alpine.cicada.lay.str.SingletonLayer;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.los.SquaredErrorLoss;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.cicada.opt.NetOptimizerFactory;
import ch.alpine.cicada.opt.NetOptimizers;
import ch.alpine.extern.ArgMax;
import ch.alpine.extern.Serialization;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.red.FirstPosition;

@ReflectionMarker
class GridworldRep extends ShowManipulate {
  private final TenGrid tenGrid = new TenGrid();
  public Integer seed = 0;
  public Integer episodeMaxLen = 20;
  public Integer episodeCount = 1000;
  public Integer transferEvery = 5;
  public Scalar p_explore = RealScalar.of(0.2);
  public Scalar eta = RealScalar.of(0.01);
  public Integer replayEvery = 5;
  public Integer replayUpdates = 2;
  public Integer bufferCapacity = 50;
  public Integer batchSize = 20;

  class Simulate {
    final Random random = new Random(seed);
    final Coinflip coinflipExplore = Coinflip.of(p_explore);
    final NetLayer netLayer;
    NetLayer netTarget;
    final NetOptimizer netOptimizer;
    final RingBuffer<StepRecord> ringBuffer = new RingBuffer<>(bufferCapacity);
    int totalUpdates = 0;

    public Simulate() {
      netLayer = NetChain.join( //
          new RescaleLayer(TenGrid.CLIP_STATE), //
          SingletonLayer.ScalarToVector, //
          NetChains.linear(ElementwiseLayers.RELU, 1, 16, 2));
      NetLayers.initialize(netLayer, random);
      NetOptimizerFactory netOptimizerFactory = NetOptimizers.SIMPLE.with(eta);
      netOptimizer = netOptimizerFactory.apply(netLayer);
      transfer();
    }

    private void transfer() {
      netTarget = Serialization.copy(netLayer);
    }

    public void episode(int start) {
      Tensor s_prev = RealScalar.of(start);
      for (int i = 0; i < episodeMaxLen; ++i) {
        if (tenGrid.isTerminal(s_prev))
          break;
        Tensor Qs = netLayer.forward(s_prev);
        Tensor actions = tenGrid.actions(null);
        int argmax = coinflipExplore.tossHead(random) //
            ? random.nextInt(actions.length())
            : ArgMax.of(Qs);
        Tensor action = actions.Get(argmax);
        Tensor s_next = tenGrid.move(s_prev, action);
        Scalar target = tenGrid.reward(s_prev, action, s_next);
        // ---
        StepRecord step = new StepRecord(s_prev, action, target, s_next, tenGrid.isTerminal(s_next));
        ringBuffer.append(step);
        s_prev = s_next;
      }
    }

    public void replay() {
      if (ringBuffer.size() < batchSize)
        return;
      for (int b = 0; b < replayUpdates; ++b) {
        Tensor xdata = Tensors.reserve(batchSize);
        Tensor targets = Tensors.reserve(batchSize);
        int[] actions = new int[batchSize];
        StepRecord[] batchSteps = new StepRecord[batchSize];
        // Phase 1: Sample batch and compute all targets BEFORE priming netLayer's batch cache.
        for (int c = 0; c < batchSize; ++c) {
          StepRecord step = ringBuffer.get(random.nextInt(ringBuffer.size()));
          batchSteps[c] = step;
          xdata.append(step.prevState());
          Scalar target = step.reward();
          actions[c] = FirstPosition.of(tenGrid.actions(null), step.action()).getAsInt();
          if (!step.isTerminal()) {
            // Double DQN: action selection via netLayer, value evaluation via netTarget.
            int bestNext = ArgMax.of(netLayer.forward(step.nextState()));
            Scalar nextQ = netTarget.forward(step.nextState()).Get(bestNext);
            target = target.add(nextQ.multiply(tenGrid.gamma()));
          }
          targets.append(target);
        }
        // Phase 2: Prime netLayer's forward cache strictly with xdata (s_prev), then backBatch.
        Tensor Y = netLayer.forwardBatch(xdata);
        Tensor predict = Tensors.vector(c -> Y.Get(c, actions[c]), batchSize);
        NetLoss netLoss = SquaredErrorLoss.INSTANCE.computeBatch(predict, targets);
        Tensor factors = netLoss.gradOutput();
        Tensor gradOutput = Tensors.vector(c -> UnitVector.of(2, actions[c]).multiply(factors.Get(c)), batchSize);
        netLayer.backBatch(gradOutput);
        netOptimizer.update();
        if (++totalUpdates % transferEvery == 0)
          transfer();
      }
    }
  }

  @Override
  protected Show getShow() {
    Timing timing = Timing.started();
    Simulate simulate = new Simulate();
    for (int ep = 1; ep <= episodeCount; ++ep) {
      int start = ThreadLocalRandom.current().nextInt(18);
      start = Math.min(start, 9);
      simulate.episode(start);
      if (ep % 5 == 0) {
        simulate.replay();
      }
    }
    Scalar scalar = timing.seconds();
    Show show = new Show("duration: " + scalar.maps(DecimalForm._2));
    Tensor Y = simulate.netLayer.forwardBatch(TenGrid.STATES);
    show.add(ListLinePlot.of(TenGrid.STATES, Y.get(Tensor.ALL, 0)));
    show.add(ListLinePlot.of(TenGrid.STATES, Y.get(Tensor.ALL, 1)));
    DiscreteQsa discreteQsa = StaticHelper.TEN_GRID_SOLVE;
    show.add(ListLinePlot.of(TenGrid.STATES, //
        TensorMap.of(s -> discreteQsa.value(s, RealScalar.of(+1)), TenGrid.STATES)));
    show.add(ListLinePlot.of(TenGrid.STATES, //
        TensorMap.of(s -> discreteQsa.value(s, RealScalar.of(-1)), TenGrid.STATES)));
    return show;
  }

  static void main() {
    new GridworldRep().runStandalone();
  }
}
