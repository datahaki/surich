// code by jph
package ch.alpine.surich.d.tic;

import java.util.HashSet;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import ch.alpine.extern.PackageTestAccess;
import ch.alpine.subare.api.DeterministicDiscreteModel;
import ch.alpine.surich.AllStatesBuilder;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ArrayReshape;
import ch.alpine.tensor.sca.Chop;

/** For Tic-Tac-Toe, I recommend a fully connected network with two hidden layers, each containing 32–64 neurons.
 * I'd start with a network of just 9 → 64 → 64 → 9. */
class TicTacToe extends DeterministicDiscreteModel {
  private static volatile Tensor ALL_STATES = null;

  @Override
  public synchronized Tensor allStates() {
    if (ALL_STATES == null)
      ALL_STATES = AllStatesBuilder.allStates(this);
    return ALL_STATES;
  }

  @Override
  public Tensor startStates() {
    return Array.zeros(1, 9);
  }

  @Override
  public Tensor actions(Tensor state) {
    // check isTerminal is needed because somebody may have won
    // even if freePos != {}
    if (isTerminal(state))
      return Tensors.unmodifiableEmpty();
    Set<Tensor> set = new HashSet<>();
    Tensor actions = Tensors.reserve(9);
    freePos(state).forEach(i -> {
      Tensor copy = state.copy();
      copy.set(RealScalar.ONE, i);
      Tensor min = StaticHelper.MIN.apply(copy);
      if (set.add(min))
        actions.append(RealScalar.of(i));
    });
    return actions;
  }

  @Override
  public Scalar gamma() {
    // any number in the inverval (-1, 0)
    return Rational.of(-9, 10);
  }

  @Override
  public Tensor move(Tensor state, Tensor action) {
    int a = ((Scalar) action).number().intValue();
    Tensor next = state.negate();
    Chop.NONE.requireZero(next.Get(a)); // check that slot is vacant
    next.set(RealScalar.MINUS_ONE, a);
    return StaticHelper.MIN.apply(next);
  }

  private static final Tensor ONES = Tensors.vector(1, 1, 1);
  private static final Tensor NEGA = ONES.negate();

  static Scalar reward(Tensor state) {
    for (int i = 0; i < 3; ++i) {
      final int fi = i;
      Tensor row = state.extract(0, 3);
      Tensor col = Tensor.of(IntStream.of(0, 3, 6).map(j -> j + fi).mapToObj(state::Get), 3);
      if (row.equals(ONES) || col.equals(ONES))
        return RealScalar.MINUS_ONE;
      if (row.equals(NEGA) || col.equals(NEGA))
        return RealScalar.ONE;
    }
    {
      Tensor row = Tensor.of(IntStream.of(0, 4, 8).mapToObj(state::Get), 3);
      Tensor col = Tensor.of(IntStream.of(2, 4, 6).mapToObj(state::Get), 3);
      if (row.equals(ONES) || col.equals(ONES))
        return RealScalar.MINUS_ONE;
      if (row.equals(NEGA) || col.equals(NEGA))
        return RealScalar.ONE;
    }
    return RealScalar.ZERO;
  }

  @Override
  protected Scalar expectedReward(Tensor state, Tensor action, Tensor next) {
    return reward(next);
  }

  @Override
  protected Scalar sampleReward(Tensor state, Tensor action, Tensor next) {
    return expectedReward(state, action, next);
  }

  @PackageTestAccess
  static IntStream freePos(Tensor state) {
    return IntStream.range(0, 9) //
        .filter(i -> Scalars.isZero(state.Get(i)));
  }

  @Override
  protected boolean isTerminal(Tensor state) {
    return Scalars.nonZero(reward(state)) //
        || freePos(state).count() == 0;
  }

  private static final String[] LABEL = { "\u00b7", "x", "o" };

  public static String toString(Tensor state) {
    return ArrayReshape.of(state, 3, 3).stream().map(row -> row.stream().map(Scalar.class::cast) //
        .map(s -> LABEL[Math.floorMod(s.number().intValue(), 3)]).collect(Collectors.joining("", "|", "|"))).collect(Collectors.joining("\n"));
  }
}
