// code by jph
package ch.alpine.surich.ch01.fwn;

import java.util.HashSet;
import java.util.List;
import java.util.OptionalInt;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

import ch.alpine.extern.PackageTestAccess;
import ch.alpine.subare.api.DeterministicDiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.surich.AllStatesBuilder;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Flatten;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.red.FirstPosition;
import ch.alpine.tensor.sca.Chop;

/** For Tic-Tac-Toe, I recommend a fully connected network with two hidden layers, each containing 32–64 neurons.
 * I'd start with a network of just 9 → 64 → 64 → 9. */
class FourWins extends DeterministicDiscreteModel {
  private final TensorUnaryOperator MIN;
  private volatile Tensor ALL_STATES = null;
  private final int n;
  private final int height;

  /** @param n
   * @param height */
  public FourWins(int n, int height) {
    MIN = StaticHelper.min(n);
    this.n = n;
    this.height = height;
  }

  @Override
  public synchronized Tensor allStates() {
    // a 4x4 grid has 80541 states
    if (ALL_STATES == null)
      ALL_STATES = AllStatesBuilder.allStates(this);
    return ALL_STATES;
  }

  @Override
  public Tensor startStates() {
    return Array.zeros(1, n, height);
  }

  @Override
  public Tensor actions(Tensor state) {
    if (isTerminal(state))
      return Tensors.unmodifiableEmpty();
    Set<Tensor> set = new HashSet<>();
    Tensor actions = Tensors.reserve(n);
    for (int i = 0; i < n; ++i) {
      OptionalInt optionalInt = freePos(state, i);
      if (optionalInt.isPresent()) {
        int j = optionalInt.getAsInt();
        Tensor copy = state.copy();
        copy.set(RealScalar.ONE, i, j);
        Tensor min = MIN.apply(copy);
        if (set.add(min))
          actions.append(RealScalar.of(i));
      }
    }
    return actions;
  }

  @Override
  public Scalar gamma() {
    // any number in the inverval (-1, 0)
    return RealScalar.of(-0.99);
  }

  @PackageTestAccess
  Tensor move(Tensor state, Tensor action) {
    int i = ((Scalar) action).number().intValue();
    OptionalInt optionalInt = freePos(state, i);
    if (optionalInt.isEmpty()) {
      IO.println(state);
      IO.println(action);
    }
    int j = optionalInt.getAsInt();
    Tensor next = state.negate();
    Chop.NONE.requireZero(next.Get(i, j)); // check that slot is vacant
    next.set(RealScalar.MINUS_ONE, i, j);
    return MIN.apply(next);
  }

  private static final Tensor ONES = Tensors.vector(1, 1, 1, 1);
  private static final Tensor NEGA = ONES.negate();

  Scalar reward(Tensor state) {
    {
      List<Integer> len = List.of(4, 1);
      for (int i = 0; i <= n - 4; ++i) {
        for (int j = 0; j < height; ++j) {
          Tensor block = Flatten.of(state.block(List.of(i, j), len));
          // IO.println(i + "," + j + " -> " + block);
          if (block.equals(ONES))
            return RealScalar.MINUS_ONE;
          if (block.equals(NEGA))
            return RealScalar.ONE;
        }
      }
    }
    {
      List<Integer> len = List.of(1, 4);
      for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= height - 4; ++j) {
          Tensor block = Flatten.of(state.block(List.of(i, j), len));
          // IO.println(i + "," + j + " -> " + block);
          if (block.equals(ONES))
            return RealScalar.MINUS_ONE;
          if (block.equals(NEGA))
            return RealScalar.ONE;
        }
      }
    }
    {
      for (int i = 0; i <= n - 4; ++i) {
        for (int j = 0; j <= height - 4; ++j) {
          {
            Tensor block = Tensors.of( //
                state.Get(i + 0, j + 0), //
                state.Get(i + 1, j + 1), //
                state.Get(i + 2, j + 2), //
                state.Get(i + 3, j + 3));
            if (block.equals(ONES))
              return RealScalar.MINUS_ONE;
            if (block.equals(NEGA))
              return RealScalar.ONE;
          }
          {
            Tensor block = Tensors.of( //
                state.Get(i + 3, j + 0), //
                state.Get(i + 2, j + 1), //
                state.Get(i + 1, j + 2), //
                state.Get(i + 0, j + 3));
            if (block.equals(ONES))
              return RealScalar.MINUS_ONE;
            if (block.equals(NEGA))
              return RealScalar.ONE;
          }
        }
      }
    }
    return RealScalar.ZERO;
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    // Throw.unless(!isTerminal(state));
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(next), next, isTerminal(next));
  }

  private static OptionalInt freePos(Tensor state, int i) {
    return FirstPosition.of(state.ref(i), RealScalar.ZERO);
  }

  private static boolean allBlocked(Tensor state) {
    return IntStream.range(0, state.length()).allMatch(i -> freePos(state, i).isEmpty());
  }

  @PackageTestAccess
  boolean isTerminal(Tensor state) {
    return Scalars.nonZero(reward(state)) //
        || allBlocked(state);
  }

  private static final String[] LABEL = { "\u00b7", "x", "o" };

  public static String toString(Tensor state) {
    return state.stream() //
        .map(row -> row.stream().map(Scalar.class::cast) //
            .map(s -> LABEL[Math.floorMod(s.number().intValue(), 3)]).collect(Collectors.joining("")))
        .collect(Collectors.joining("\n"));
  }
}
