// code by jph
package ch.alpine.surich.d.grid3;

import ch.alpine.subare.api.DeterministicDiscreteModel;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

/** Example 3.8 p.64: Gridworld
 * 
 * infinite task on 4x4 grid
 * expected reward only bounded because of discount factor gamma */
public class Ch03Gridworld extends DeterministicDiscreteModel {
  private static final Tensor WARP1_ANTE = Tensors.vector(0, 1); // A
  private static final Tensor WARP1_POST = Tensors.vector(4, 1); // A'
  private static final Tensor WARP2_ANTE = Tensors.vector(0, 3); // B
  private static final Tensor WARP2_POST = Tensors.vector(2, 3); // B'
  private static final Clip CLIP = Clips.positive(4);
  private static final Tensor ACTIONS = Tensors.matrix(new Number[][] { //
      { 0, -1 }, //
      { 0, +1 }, //
      { -1, 0 }, //
      { +1, 0 } //
  }).unmodifiable();
  // ---
  private final Tensor states = Flatten.of(Array.of(Tensors::vector, 5, 5), 1).unmodifiable();

  @Override
  public Tensor allStates() {
    return states;
  }

  @Override
  public Tensor startStates() {
    return states;
  }

  @Override
  public Tensor actionsOfNonTerminal(Tensor state) {
    return ACTIONS;
  }

  @Override
  public Scalar gamma() {
    return RealScalar.of(0.9);
  }

  @Override
  public Tensor move(Tensor state, Tensor action) {
    if (state.equals(WARP1_ANTE))
      return WARP1_POST;
    if (state.equals(WARP2_ANTE))
      return WARP2_POST;
    return state.add(action).maps(CLIP);
  }

  @Override
  protected Scalar expectedReward(Tensor state, Tensor action, Tensor next) {
    if (state.equals(WARP1_ANTE))
      return RealScalar.of(10);
    if (state.equals(WARP2_ANTE))
      return RealScalar.of(5);
    // check if action would take agent off the board
    Tensor effective = state.add(action);
    return effective.maps(CLIP).equals(effective) //
        ? RealScalar.ZERO
        : RealScalar.NEGATIVE_ONE;
  }

  @Override
  protected Scalar sampleReward(Tensor state, Tensor action, Tensor next) {
    return expectedReward(state, action, next);
  }

  @Override
  protected boolean isTerminal(Tensor state) {
    return false;
  }
}
