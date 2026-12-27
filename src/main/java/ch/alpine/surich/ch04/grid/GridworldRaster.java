// code by jph
package ch.alpine.surich.ch04.grid;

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

class GridworldRaster implements StateRaster, StateActionRaster {
  private final Ch04Gridworld gridworld;
  private final Index indexActions;

  public GridworldRaster(Ch04Gridworld gridworld) {
    this.gridworld = gridworld;
    indexActions = Index.build(gridworld.actions(null));
  }

  @Override
  public FullDiscreteModel discreteModel() {
    return gridworld;
  }

  @Override
  public Dimension dimensionStateRaster() {
    return new Dimension(Ch04Gridworld.NX, Ch04Gridworld.NY);
  }

  @Override
  public List<Integer> point(Tensor state) {
    return StateRasters.canonicPoint(state);
  }

  @Override
  public Dimension dimensionStateActionRaster() {
    return new Dimension((Ch04Gridworld.NX + 1) * 4 - 1, Ch04Gridworld.NY);
  }

  @Override
  public IntPoint point(Tensor state, Tensor action) {
    int sx = Scalars.intValueExact(state.Get(0));
    int sy = Scalars.intValueExact(state.Get(1));
    int a = indexActions.of(action);
    return new IntPoint(sx + (Ch04Gridworld.NX + 1) * a, sy);
  }

  @Override
  public Scalar scaleLoss() {
    return RealScalar.of(1);
  }

  @Override
  public Scalar scaleQdelta() {
    return RealScalar.of(15);
  }

  @Override
  public int joinAlongDimension() {
    return 0;
  }
}
