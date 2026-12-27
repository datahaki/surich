// code by jph
package ch.alpine.surich.dql.ten;

import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.mod.DeterministicStandardModel;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.mod.StandardModel;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;

class TenGrid extends DeterministicStandardModel implements StandardModel, MonteCarloInterface {
  public static final Tensor STATES = Range.of(0, 10).unmodifiable(); // {0,1,...,9}
  public static final Clip CLIP_STATE = Clips.positive(9);
  private static final Scalar GAMMA = RealScalar.of(0.9);
  private static final Tensor ACTIONS = Tensors.vector(-1, 1).unmodifiable();
  // ---
  private final Scalar terminal;

  public TenGrid(int terminal) {
    this.terminal = RealScalar.of(terminal);
  }

  @Override
  public Tensor states() {
    return STATES;
  }

  @Override
  public Tensor startStates() {
    return Tensor.of(STATES.stream().filter(s -> !isTerminal(s)));
  }

  @Override
  public Tensor actions(Tensor state) {
    return ACTIONS; // left, right
  }

  @Override
  public Scalar gamma() {
    return GAMMA;
  }

  public Tensor move(Tensor state, Tensor action) {
    return isTerminal(state) //
        ? state
        : state.add(action).maps(CLIP_STATE);
  }

  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    return isTerminal(state) //
        ? RealScalar.ZERO
        : RealScalar.of(isTerminal(next) ? 10 : -1);
  }

  @Override
  public StepRecord saSample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  private boolean isTerminal(Tensor state) {
    return state.equals(terminal);
  }
}
