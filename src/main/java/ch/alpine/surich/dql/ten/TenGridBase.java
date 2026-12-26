// code by jph
package ch.alpine.surich.dql.ten;

import java.awt.BasicStroke;
import java.awt.Stroke;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.Showable;
import ch.alpine.bridge.fig.plt.ListLinePlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.bridge.util.Fuse;
import ch.alpine.cicada.lay.NetLayer;
import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.TensorMap;
import ch.alpine.tensor.col.ColorDataIndexed;
import ch.alpine.tensor.col.ColorDataLists;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.qty.Timing;
import ch.alpine.tensor.sca.Chop;

@ReflectionMarker
abstract class TenGridBase extends ShowManipulate {
  private static final Stroke STROKE = //
      new BasicStroke(1.5f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL, 0, new float[] { 3 }, 0);
  final TenGrid tenGrid = new TenGrid(8);
  public Integer seed = 0;
  public final TenGridParam tenGridParam = new TenGridParam();
  public transient Fuse redo = Fuse.init();

  abstract NetLayer train();

  @Override
  protected final Show getShow() {
    Timing timing = Timing.started();
    NetLayer netLayer = train();
    Scalar scalar = timing.seconds();
    Show show = new Show("duration: " + scalar.maps(DecimalForm._2));
    DiscreteQsa discreteQsa = ActionValueIteration.solve(tenGrid, Chop._03);
    final Tensor actions = tenGrid.actions(null);
    ColorDataIndexed cdi = ColorDataLists._097.strict();
    for (int a = 0; a < actions.length(); ++a) {
      final int fa = a;
      {
        Tensor Y = netLayer.forwardBatch(TenGrid.STATES);
        Showable showable = show.add(ListLinePlot.of(TenGrid.STATES, Y.get(Tensor.ALL, a)));
        showable.setColor(cdi.getColor(a));
        showable.setLabel("approx Q " + actions.ref(fa));
      }
      {
        Showable showable = show.add(ListLinePlot.of(TenGrid.STATES, //
            TensorMap.of(s -> discreteQsa.value(s, actions.ref(fa)), TenGrid.STATES)));
        showable.setColor(cdi.getColor(a));
        showable.setStroke(STROKE);
        showable.setLabel("exact Q " + actions.ref(fa));
      }
    }
    return show;
  }
}
