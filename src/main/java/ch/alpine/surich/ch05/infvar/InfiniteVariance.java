// code by jph
package ch.alpine.surich.ch05.infvar;

import java.util.List;

import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.MonteCarloInterface;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StandardModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.num.Boole;

/** Example 5.5 p.106: Infinite Variance */
public class InfiniteVariance implements StandardModel, MonteCarloInterface, ActionValueInterface {
  static final Scalar BACK = RealScalar.ZERO;
  static final Scalar END = RealScalar.ONE;
  static final Scalar END_PROB = RealScalar.of(0.1);
  private static final Tensor STATES = Tensors.of(BACK, END).unmodifiable();
  private static final Tensor ACTIONS = Tensors.of(BACK, END).unmodifiable(); // increment
  private static final Coinflip COINFLIP = Coinflip.of(END_PROB);
  public static final InfiniteVariance INSTANCE = new InfiniteVariance();

  @Override
  public Tensor states() {
    return STATES;
  }

  @Override
  public Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? Tensors.of(END)
        : ACTIONS;
  }

  @Override
  public Scalar gamma() {
    return RealScalar.ONE;
  }

  // ---
  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    return Boole.of(action.equals(BACK) && isTerminal(next));
  }

  public Tensor move(Tensor state, Tensor action) {
    if (isTerminal(state))
      return state;
    if (action.equals(END))
      return END; // END is used as state
    if (COINFLIP.tossHead())
      return END; // END is used as state
    return BACK; // BACK is used as state
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  // ---
  @Override
  public List<SaResult> saResults(Tensor state, Tensor action) {
    if (isTerminal(state) || action.equals(END))
      return List.of(new SaResult(RealScalar.ZERO, END, RealScalar.ONE));
    // case: action == BACK
    return List.of( //
        new SaResult(RealScalar.ZERO, BACK, RealScalar.ONE.subtract(END_PROB)), //
        new SaResult(RealScalar.ONE, END, END_PROB) //
    );
  }

  @Override // from MonteCarloInterface
  public Tensor startStates() {
    return Tensors.vector(0);
  }

  // ---
  public boolean isTerminal(Tensor state) {
    return state.equals(END); // END is used as state
  }
}
