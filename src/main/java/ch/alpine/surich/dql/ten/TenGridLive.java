// code by jph
package ch.alpine.surich.dql.ten;

import java.util.Random;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.Fuse;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.cicada.lay.NetLayers;
import ch.alpine.cicada.mod.NetModel;
import ch.alpine.cicada.opt.NetOptimizer;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.dql.LiveLearn;
import ch.alpine.surich.dql.LiveLearn.Simulate;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.sca.Chop;

@ReflectionMarker
class TenGridLive extends ShowManipulate {
  private final TenGrid tenGrid = new TenGrid(8);
  public Integer seed = 0;
  public final TenGridParam tenGridParam = new TenGridParam();
  public transient Fuse redo = Fuse.init();
  public final LiveLearn liveLearn = new LiveLearn();

  @Override
  protected Show getShow() {
    Timing timing = Timing.started();
    NetModel netModel = tenGridParam.create();
    NetLayer netLayer = netModel.netLayer();
    final Random random = new Random(seed);
    NetLayers.initialize(netLayer, random);
    NetOptimizer netOptimizer = tenGridParam.netOptimizer(netLayer);
    Simulate simulate = liveLearn.new Simulate(tenGrid, netModel, netOptimizer);
    Tensor startStates = tenGrid.startStates();
    for (int ep = 1; ep <= tenGridParam.episodeCount; ++ep) {
      int start = random.nextInt(startStates.length());
      simulate.episode(startStates.ref(start), tenGridParam.p_explore, random);
    }
    Scalar scalar = timing.seconds();
    Show show = new Show("duration: " + scalar.maps(DecimalForm._2));
    Tensor Y = netLayer.forwardBatch(TenGrid.STATES);
    show.add(ListLinePlot.of(TenGrid.STATES, Y.get(Tensor.ALL, 0)));
    show.add(ListLinePlot.of(TenGrid.STATES, Y.get(Tensor.ALL, 1)));
    DiscreteQsa discreteQsa = ActionValueIteration.solve(tenGrid, Chop._03);
    show.add(ListLinePlot.of(TenGrid.STATES, //
        TensorMap.of(s -> discreteQsa.value(s, RealScalar.of(+1)), TenGrid.STATES)));
    show.add(ListLinePlot.of(TenGrid.STATES, //
        TensorMap.of(s -> discreteQsa.value(s, RealScalar.of(-1)), TenGrid.STATES)));
    return show;
  }

  static void main() {
    new TenGridLive().runStandalone();
  }
}
