// code by jph
package ch.alpine.surich.d.cliff;

import ch.alpine.subare.api.DeterministicDiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.nrm.Vector1Norm;
import ch.alpine.tensor.num.Boole;
import ch.alpine.tensor.sca.Clip;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.Sign;

/** Example 6.6 p. 132, cliff walking */
public class Cliffwalk extends DeterministicDiscreteModel {
  static final Scalar PRICE_CLIFF = RealScalar.of(-20);
  static final Scalar PRICE_MOVE = RealScalar.MINUS_ONE;
  // ---
  final int NX;
  final int NY;
  final int MX;
  final int MY;
  final Tensor START;
  final Tensor GOAL;
  final Clip CLIP_X;
  final Clip CLIP_Y;
  // ---
  private final Tensor states;
  static final Tensor ACTIONS = Tensors.matrix(new Number[][] { //
      { +1, 0 }, //
      { -1, 0 }, //
      { 0, +1 }, //
      { 0, -1 } //
  }).unmodifiable();

  /** @param NX
   * @param NY */
  public Cliffwalk(int NX, int NY) {
    this.NX = NX;
    this.NY = NY;
    MX = NX - 1;
    MY = NY - 1;
    START = Tensors.vector(0, MY).unmodifiable();
    GOAL = Tensors.vector(MX, MY).unmodifiable();
    CLIP_X = Clips.positive(MX);
    CLIP_Y = Clips.positive(MY);
    Tensor pre = Tensors.empty();
    for (Tensor coord : Flatten.of(Array.of(Tensors::vector, NX, NY), 1))
      if (!isCliff(coord))
        pre.append(coord);
    states = pre.unmodifiable();
  }

  @Override
  public Tensor allStates() {
    return states;
  }

  @Override
  public Tensor startStates() {
    return Tensors.of(START);
  }

  @Override
  public Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? Tensors.unmodifiableEmpty()
        : ACTIONS;
  }

  @Override
  public Scalar gamma() {
    return RealScalar.ONE;
  }

  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    if (isTerminal(next))
      return Boole.of(!isTerminal(state));
    if (next.equals(START) && Scalars.lessThan( //
        RealScalar.ONE, Vector1Norm.between(state, next)))
      return PRICE_CLIFF; // walked off cliff
    return PRICE_MOVE; // -1 until goal is reached
  }

  @Override
  public Tensor move(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    Tensor next = state.add(action);
    next.set(CLIP_X, 0);
    next.set(CLIP_Y, 1);
    if (isCliff(next))
      return START;
    return next;
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  boolean isCliff(Tensor coord) {
    Scalar x = coord.Get(0);
    return coord.Get(1).equals(RealScalar.of(MY)) && //
        Sign.isPositive(x) && Scalars.lessThan(x, RealScalar.of(MX));
  }

  public boolean isTerminal(Tensor state) {
    return state.equals(GOAL);
  }
}
