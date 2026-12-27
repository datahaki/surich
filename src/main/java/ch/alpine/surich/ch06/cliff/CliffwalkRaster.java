// code by jph
package ch.alpine.surich.ch06.cliff;

import java.awt.Dimension;
import java.util.List;

import ch.alpine.subare.math.Index;
import ch.alpine.subare.mod.FullDiscreteModel;
import ch.alpine.surich.util.gfx.IntPoint;
import ch.alpine.surich.util.gfx.StateActionRaster;
import ch.alpine.surich.util.gfx.StateRaster;
import ch.alpine.surich.util.gfx.StateRasters;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;

class CliffwalkRaster implements StateRaster, StateActionRaster {
  private final Cliffwalk cliffwalk;
  private final Index indexActions;

  public CliffwalkRaster(Cliffwalk cliffwalk) {
    this.cliffwalk = cliffwalk;
    indexActions = Index.build(Cliffwalk.ACTIONS);
  }

  @Override
  public FullDiscreteModel discreteModel() {
    return cliffwalk;
  }

  @Override
  public Dimension dimensionStateRaster() {
    return new Dimension(cliffwalk.NX, cliffwalk.NY);
  }

  @Override
  public List<Integer> point(Tensor state) {
    return StateRasters.canonicPoint(state);
  }

  @Override
  public Dimension dimensionStateActionRaster() {
    return new Dimension(cliffwalk.NX, (cliffwalk.NY + 1) * 4 - 1);
  }

  @Override
  public IntPoint point(Tensor state, Tensor action) {
    int sx = Scalars.intValueExact(state.Get(0));
    int sy = Scalars.intValueExact(state.Get(1));
    int a = indexActions.of(action);
    return new IntPoint(sx, sy + (cliffwalk.NY + 1) * a);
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
