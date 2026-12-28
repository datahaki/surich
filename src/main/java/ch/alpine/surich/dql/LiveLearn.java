// code by jph
package ch.alpine.surich.dql;

import java.util.random.RandomGenerator;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.extern.ArgMax;
import ch.alpine.extern.Serialization;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.red.Max;

@ReflectionMarker
public class LiveLearn {
  public Integer transferEvery = 5;

  public class Simulate {
    public Integer episodeMaxLen = 20;
    private final DiscreteModel discreteModel;
    private final NetModel netModel;
    private final NetLayer netLayer;
    private NetLayer netTarget;
    private final NetOptimizer netOptimizer;
    private int totalEpisodes = 0;

    public Simulate(DiscreteModel discreteModel, NetModel netModel, NetOptimizer netOptimizer) {
      this.discreteModel = discreteModel;
      this.netModel = netModel;
      netLayer = netModel.netLayer();
      this.netOptimizer = netOptimizer;
      transfer();
    }

    private void transfer() {
      netTarget = Serialization.copy(netLayer);
    }

    public void episode(Tensor s_prev, Scalar p_explore, RandomGenerator random) {
      final Coinflip coinflipExplore = Coinflip.of(p_explore);
      for (int i = 0; i < episodeMaxLen; ++i) {
        Tensor Qs = netLayer.forward(s_prev);
        Tensor actions = discreteModel.actions(s_prev);
        int argmax = coinflipExplore.tossHead(random) //
            ? random.nextInt(actions.length())
            : ArgMax.of(Qs);
        Tensor action = actions.Get(argmax);
        StepRecord saSample = discreteModel.sample(s_prev, action);
        Tensor s_next = saSample.nextState();
        Scalar target = saSample.reward();
        boolean isTerminal = saSample.isTerminal();
        if (!isTerminal)
          target = target.add(Max.of(netTarget.forward(s_next)).multiply(discreteModel.gamma()));
        NetLoss netLoss = netModel.lossFunction().compute(Qs.Get(argmax), target);
        Scalar factor = (Scalar) netLoss.gradOutput();
        Tensor gradOutput = UnitVector.of(2, argmax).multiply(factor);
        netLayer.back(gradOutput);
        netOptimizer.update();
        s_prev = s_next;
        if (isTerminal)
          break;
      }
      ++totalEpisodes;
      if (totalEpisodes % transferEvery == 0)
        transfer();
    }
  }
}
