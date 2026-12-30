// code by jph
package ch.alpine.surich.d.nim;

import java.util.HashSet;
import java.util.Set;

import ch.alpine.extern.Integers;
import ch.alpine.extern.PackageTestAccess;
import ch.alpine.subare.api.DeterministicDiscreteModel;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.surich.AllStatesBuilder;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.TensorComparator;
import ch.alpine.tensor.api.TensorUnaryOperator;
import ch.alpine.tensor.num.Boole;
import ch.alpine.tensor.num.SymmetricGroup;
import ch.alpine.tensor.sca.Chop;

/** For Tic-Tac-Toe, I recommend a fully connected network with two hidden layers, each containing 32–64 neurons.
 * I'd start with a network of just 9 → 64 → 64 → 9. */
class NimModel extends DeterministicDiscreteModel {
  private final TensorUnaryOperator MIN;
  private volatile Tensor ALL_STATES = null;
  private final Tensor start;

  /** @param start */
  public NimModel(Tensor start) {
    this.start = start;
    int n = start.length();
    MIN = SymmetricGroup.of(n).minimum(n, TensorComparator.INSTANCE);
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
    return Tensor.wrap(start);
  }

  @Override
  public Tensor actions(Tensor state) {
    if (isTerminal(state))
      return Tensors.unmodifiableEmpty();
    Set<Tensor> set = new HashSet<>();
    Tensor actions = Tensors.empty();
    int n = Integers.requireEquals(start.length(), state.length());
    for (int i = 0; i < n; ++i) {
      int free = state.Get(i).number().intValue();
      for (int j = 1; j <= free; ++j) {
        Tensor copy = state.copy();
        Scalar take = RealScalar.of(j);
        copy.set(s -> s.subtract(take), i);
        Tensor min = MIN.apply(copy);
        if (set.add(min))
          actions.append(Tensors.vector(i, j));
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
    int i = action.Get(0).number().intValue();
    int j = action.Get(1).number().intValue();
    Tensor next = state.copy();
    next.set(s -> s.subtract(RealScalar.of(j)), i);
    return MIN.apply(next);
  }

  Scalar reward(Tensor state) {
    return Boole.of(isTerminal(state));
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(next), next, isTerminal(next));
  }

  @PackageTestAccess
  boolean isTerminal(Tensor state) {
    return Chop.NONE.allZero(state);
  }

  public static String toString(Tensor state) {
    return state.toString();
  }
}
