// code by jph
package ch.alpine.surich.d.ten;

import ch.alpine.subare.api.DeterministicDiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

class TenGrid extends DeterministicDiscreteModel {
  public static final Tensor STATES = Range.of(0, 10).unmodifiable(); // {0,1,...,9}
  public static final Clip CLIP_STATE = Clips.positive(9);
  private static final Scalar GAMMA = RealScalar.of(0.9);
  public static final Tensor ACTIONS = Tensors.vector(-1, 1).unmodifiable();
  // ---
  private final Scalar terminal;

  public TenGrid(int terminal) {
    this.terminal = RealScalar.of(terminal);
  }

  @Override
  public Tensor allStates() {
    return STATES;
  }

  @Override
  public Tensor startStates() {
    return Tensor.of(STATES.stream().filter(s -> !isTerminal(s)));
  }

  @Override
  public Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? Tensors.unmodifiableEmpty()
        : ACTIONS; // left, right
  }

  @Override
  public Scalar gamma() {
    return GAMMA;
  }

  @Override
  public Tensor move(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    return state.add(action).maps(CLIP_STATE);
  }

  public Scalar reward(Tensor next) {
    return RealScalar.of(isTerminal(next) ? 10 : -1);
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(next), next, isTerminal(next));
  }

  private boolean isTerminal(Tensor state) {
    return state.equals(terminal);
  }
}
