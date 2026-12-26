// code by jph
package ch.alpine.surich.dql.ten;

import java.util.Random;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.mod.DeterministicStandardModel;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.dql.ReplayLearn;
import ch.alpine.surich.dql.ReplayLearn.Simulate;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.sca.Chop;

@ReflectionMarker
class TenGridReplay extends ShowManipulate {
  private final MonteCarloInterface tenGrid = new TenGrid(8);
  public Integer seed = 0;
  public final TenGridParam tenGridParam = new TenGridParam();
  public Integer replayEvery = 5;
  public final ReplayLearn replayLearn = new ReplayLearn();

  @Override
  protected Show getShow() {
    Timing timing = Timing.started();
    NetModel netModel = tenGridParam.create();
    NetLayer netLayer = netModel.netLayer();
    Random random = new Random(seed);
    NetLayers.initialize(netLayer, random);
    NetOptimizer netOptimizer = tenGridParam.netOptimizer(netLayer);
    Simulate simulate = replayLearn.new Simulate(tenGrid, netModel, netOptimizer);
    Tensor startStates = tenGrid.startStates();
    for (int ep = 1; ep <= tenGridParam.episodeCount; ++ep) {
      int start = random.nextInt(startStates.length());
      simulate.episode(startStates.ref(start), tenGridParam.p_explore, random);
      if (ep % replayEvery == 0)
        simulate.replay(random);
    }
    Scalar scalar = timing.seconds();
    Show show = new Show("duration: " + scalar.maps(DecimalForm._2));
    DiscreteQsa discreteQsa = ActionValueIteration.solve((DeterministicStandardModel) tenGrid, Chop._03);
    final Tensor actions = tenGrid.actions(null);
    for (int a = 0; a < actions.length(); ++a) {
      final int fa = a;
      show.add(ListLinePlot.of(TenGrid.STATES, //
          TensorMap.of(s -> discreteQsa.value(s, actions.ref(fa)), TenGrid.STATES))).setLabel("exact Q " + actions.ref(fa));
      Tensor Y = netLayer.forwardBatch(TenGrid.STATES);
      show.add(ListLinePlot.of(TenGrid.STATES, Y.get(Tensor.ALL, a))).setLabel("approx Q " + actions.ref(fa));
    }
    return show;
  }

  static void main() {
    new TenGridReplay().runStandalone();
  }
}
