// code by jph
package ch.alpine.surich.ch05.infvar;

import java.util.List;

import ch.alpine.subare.math.Coinflip;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.mod.SaResult;
import ch.alpine.subare.mod.StandardModel;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.num.Boole;
import ch.alpine.tensor.red.KroneckerDelta;

/** Example 5.5 p.106: Infinite Variance */
public class InfiniteVariance implements StandardModel, MonteCarloInterface {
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
  @Override
  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    return Boole.of(action.equals(BACK) && isTerminal(next));
  }

  @Override // from MoveInterface
  public Tensor move(Tensor state, Tensor action) {
    if (isTerminal(state))
      return state;
    if (action.equals(END))
      return END; // END is used as state
    if (COINFLIP.tossHead())
      return END; // END is used as state
    return BACK; // BACK is used as state
  }

  // ---
  @Override
  public List<SaResult> saResult(Tensor state, Tensor action) {
    if (isTerminal(state) || action.equals(END))
      return List.of(new SaResult(RealScalar.ZERO, END, RealScalar.ONE));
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
  @Override // from TerminalInterface
  public boolean isTerminal(Tensor state) {
    return state.equals(END); // END is used as state
  }

  // ---
  @Override // from TransitionInterface
  public Tensor transitions(Tensor state, Tensor action) {
    return isTerminal(state) ? Tensors.of(state) : states();
  }

  @Override // from TransitionInterface
  public Scalar transitionProbability(Tensor state, Tensor action, Tensor next) {
    if (isTerminal(state))
      return KroneckerDelta.of(state, next);
    // state == 0
    if (action.equals(END))
      return KroneckerDelta.of(END, next);
    // action == BACK
    return next.equals(BACK) //
        ? RealScalar.ONE.subtract(END_PROB)
        : END_PROB;
  }

  @Override // from ActionValueInterface
  public Scalar expectedReward(Tensor state, Tensor action) {
    if (state.equals(BACK) && action.equals(BACK))
      return END_PROB; // 0.1 * 1
    return RealScalar.ZERO;
  }
}
