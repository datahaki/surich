// code by jph
package ch.alpine.surich.ch06.windy;

import java.awt.Dimension;

import ch.alpine.subare.math.Index;
import ch.alpine.subare.mod.FullDiscreteModel;
import ch.alpine.surich.util.gfx.IntPoint;
import ch.alpine.surich.util.gfx.StateActionRaster;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;

class WindygridRaster implements StateActionRaster {
  private final Windygrid windygrid;
  private final Index indexActions;

  public WindygridRaster(Windygrid windygrid) {
    this.windygrid = windygrid;
    indexActions = Index.build(windygrid.actions);
  }

  @Override
  public FullDiscreteModel discreteModel() {
    return windygrid;
  }

  @Override
  public Dimension dimensionStateActionRaster() {
    return new Dimension(Windygrid.NX, (Windygrid.NY + 1) * 4 - 1);
  }

  @Override
  public IntPoint point(Tensor state, Tensor action) {
    int sx = Scalars.intValueExact(state.Get(0));
    int sy = Scalars.intValueExact(state.Get(1));
    int a = indexActions.of(action);
    return new IntPoint(sx, sy + (Windygrid.NY + 1) * a);
  }

  @Override
  public Scalar scaleLoss() {
    return RealScalar.of(100);
  }

  @Override
  public Scalar scaleQdelta() {
    return RealScalar.of(15);
  }

  @Override
  public int joinAlongDimension() {
    return 1;
  }
}
