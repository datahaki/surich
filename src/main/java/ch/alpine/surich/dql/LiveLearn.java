// code by jph
package ch.alpine.surich.dql;

import java.util.random.RandomGenerator;

import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.los.NetLoss;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.extern.ArgMax;
import ch.alpine.extern.Serialization;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.mod.SaSample;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.red.Max;

public class LiveLearn {
  public Integer transferEvery = 5;

  public class Simulate {
    public Integer episodeMaxLen = 20;
    private final MonteCarloInterface monteCarloInterface;
    private final NetModel netModel;
    private final NetLayer netLayer;
    private NetLayer netTarget;
    private final NetOptimizer netOptimizer;
    private int totalEpisodes = 0;

    public Simulate(MonteCarloInterface monteCarloInterface, NetModel netModel, NetOptimizer netOptimizer) {
      this.monteCarloInterface = monteCarloInterface;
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
        if (monteCarloInterface.isTerminal(s_prev))
          break;
        Tensor Qs = netLayer.forward(s_prev);
        Tensor actions = monteCarloInterface.actions(s_prev);
        int argmax = coinflipExplore.tossHead(random) //
            ? random.nextInt(actions.length())
            : ArgMax.of(Qs);
        Tensor action = actions.Get(argmax);
        SaSample saSample = monteCarloInterface.saSample(s_prev, action);
        Tensor s_next = saSample.next();
        Scalar target = saSample.reward();
        boolean done = monteCarloInterface.isTerminal(s_next);
        if (!done)
          target = target.add(Max.of(netTarget.forward(s_next)).multiply(monteCarloInterface.gamma()));
        NetLoss netLoss = netModel.lossFunction().compute(Qs.Get(argmax), target);
        Scalar factor = (Scalar) netLoss.gradOutput();
        Tensor gradOutput = UnitVector.of(2, argmax).multiply(factor);
        netLayer.back(gradOutput);
        netOptimizer.update();
        s_prev = s_next;
      }
      ++totalEpisodes;
      if (totalEpisodes % transferEvery == 0)
        transfer();
    }
  }
}
