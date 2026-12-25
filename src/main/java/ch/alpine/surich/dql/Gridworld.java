// code by jph
package ch.alpine.surich.dql;

import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.Fuse;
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
import ch.alpine.subare.math.Coinflip;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.alg.UnitVector;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.red.Max;

@ReflectionMarker
class Gridworld extends ShowManipulate {
  private final TenGrid tenGrid = new TenGrid();
  public Integer seed = 0;
  final int episodeMaxLen = 20;
  public Scalar p_explore = RealScalar.of(0.2);
  public Integer episodeCount = 1000;
  public Integer transferEvery = 5;
  public NetOptimizers netOptimizers = NetOptimizers.ADAM_W;
  public Scalar eta = RealScalar.of(0.03);
  public transient Fuse redo = Fuse.init();

  class Simulate {
    final Random random = new Random(seed);
    final Coinflip coinflipExplore = Coinflip.of(p_explore);
    final NetLayer netPredic;
    NetLayer netTarget;
    final NetOptimizer netOptimizer;

    public Simulate() {
      netPredic = NetChain.join( //
          new RescaleLayer(TenGrid.CLIP_STATE), //
          SingletonLayer.ScalarToVector, //
          NetChains.linear(ElementwiseLayers.RELU, 1, 16, 2));
      NetLayers.initialize(netPredic, random);
      NetOptimizerFactory netOptimizerFactory = netOptimizers.with(eta);
      netOptimizer = netOptimizerFactory.apply(netPredic);
      transfer();
    }

    private void transfer() {
      netTarget = Serialization.copy(netPredic);
    }

    public void episode(int start) {
      Tensor s_prev = RealScalar.of(start);
      for (int i = 0; i < episodeMaxLen; ++i) {
        if (tenGrid.isTerminal(s_prev))
          break;
        Tensor Qs = netPredic.forward(s_prev);
        Tensor actions = tenGrid.actions(null);
        int argmax = coinflipExplore.tossHead(random) //
            ? random.nextInt(actions.length())
            : ArgMax.of(Qs);
        Tensor action = actions.Get(argmax);
        Tensor s_next = tenGrid.move(s_prev, action);
        Scalar target = tenGrid.reward(s_prev, action, s_next);
        boolean done = tenGrid.isTerminal(s_next);
        if (!done)
          target = target.add(Max.of(netTarget.forward(s_next)).multiply(tenGrid.gamma()));
        NetLoss netLoss = SquaredErrorLoss.INSTANCE.compute(Qs.Get(argmax), target);
        Scalar factor = (Scalar) netLoss.gradOutput();
        Tensor gradOutput = UnitVector.of(2, argmax).multiply(factor);
        netPredic.back(gradOutput);
        netOptimizer.update();
        s_prev = s_next;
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
      if (ep % transferEvery == 0)
        simulate.transfer();
    }
    Scalar scalar = timing.seconds();
    Show show = new Show("duration: " + scalar.maps(DecimalForm._2));
    Tensor Y = simulate.netPredic.forwardBatch(TenGrid.STATES);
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
    new Gridworld().runStandalone();
  }
}
