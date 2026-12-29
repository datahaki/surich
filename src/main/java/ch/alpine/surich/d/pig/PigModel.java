package ch.alpine.surich.d.pig;

import java.util.List;

import ch.alpine.subare.api.ActionValueInterface;
import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.math.Coinflip;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.sca.Clips;

/** game idea taken from gemini */
record PigModel(Scalar p_win) implements DiscreteModel, ActionValueInterface {
  private static final int MAX = 10;
  private static final Scalar TERMINAL = RealScalar.MINUS_ONE;

  @Override
  public Tensor allStates() {
    return Range.of(-1, MAX + 1);
  }

  @Override
  public Tensor startStates() {
    return Array.zeros(1, 1);
  }

  @Override
  public Tensor actions(Tensor state) {
    if (isTerminal(state))
      return Tensors.unmodifiableEmpty();
    return Tensors.vector(0, 1);
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    if (action.equals(RealScalar.ZERO)) {
      if (Coinflip.of(p_win).tossHead()) {
        Scalar next = Clips.positive(MAX).apply(RealScalar.ONE.add(state));
        return new StepRecord(state, action, RealScalar.ZERO, next, false);
      }
      return new StepRecord(state, action, RealScalar.ZERO, TERMINAL, true);
    }
    return new StepRecord(state, action, (Scalar) state, TERMINAL, true);
  }

  @Override
  public Scalar gamma() {
    return RealScalar.ONE;
  }

  static boolean isTerminal(Tensor state) {
    return TERMINAL.equals(state);
  }

  @Override
  public List<SaResult> saResults(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    if (action.equals(RealScalar.ZERO)) {
      Scalar next = Clips.positive(MAX).apply(RealScalar.ONE.add(state));
      return List.of( //
          new SaResult(RealScalar.ZERO, next, p_win), //
          new SaResult(RealScalar.ZERO, TERMINAL, RealScalar.ONE.subtract(p_win)));
    }
    return List.of(new SaResult((Scalar) state, TERMINAL, RealScalar.ONE));
  }
}
