// code by jph
package ch.alpine.surich.d.walk;

import java.util.List;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.Last;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.num.Boole;

/** Example 6.2: Random Walk, p.133 */
class Randomwalk implements DiscreteModel {
  private static final Coinflip COINFLIP = Coinflip.of(Rational.HALF);
  // ---
  private static final Tensor TERMINATE1 = RealScalar.ZERO; // A
  // ---
  private final Tensor states;
  private final Tensor terminate2; // A'

  /** Context:
   * Example 6.2 uses 5 non-terminating states
   * Example 7.1 uses 19 non-terminating states
   * 
   * @param numel number of non-terminating states */
  public Randomwalk(int numel) {
    states = Range.of(0, numel + 2).unmodifiable();
    terminate2 = Last.of(states);
  }

  @Override
  public Tensor allStates() {
    return states;
  }

  @Override
  public Tensor startStates() {
    return Tensors.vector(allStates().length() / 2);
  }

  @Override
  public Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? Tensors.unmodifiableEmpty()
        : Tensors.vector(0);
  }

  @Override
  public Scalar gamma() {
    return RealScalar.ONE;
  }

  // ---
  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    return Boole.of(!isTerminal(state) && next.equals(terminate2));
  }

  public Tensor move(Tensor state, Tensor action) {
    if (isTerminal(state))
      return state;
    return COINFLIP.tossHead() //
        ? state.add(RealScalar.ONE)
        : state.subtract(RealScalar.ONE);
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  @Override
  public List<SaResult> saResults(Tensor state, Tensor action) {
    throw new UnsupportedOperationException();
  }

  public boolean isTerminal(Tensor state) {
    return state.equals(TERMINATE1) //
        || state.equals(terminate2);
  }
}
