// code by jph
package ch.alpine.surich.ch05.wireloop;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.mod.DeterministicStandardModel;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.subare.mod.StandardModel;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.api.TensorScalarFunction;

/** Example 5.2 p.95: Soap Bubble
 * a classical Dirichlet problem
 * 
 * References:
 * Kakutani (1945)
 * Hersh, and Griego (1969)
 * Doyle, and Snell (1984) */
public class Wireloop extends DeterministicStandardModel implements StandardModel, MonteCarloInterface {
  static final Tensor WHITE = Tensors.vector(255, 255, 255, 255);
  static final Tensor GREEN = Tensors.vector(0, 255, 0, 255);
  // ---
  static final Tensor ACTIONS = Tensors.matrix(new Number[][] { //
      { -1, 0 }, //
      { +1, 0 }, //
      { 0, -1 }, //
      { 0, +1 } //
  }).unmodifiable();
  static final Tensor ACTIONS_TERMINAL = Array.zeros(1, 2).unmodifiable();
  // ---
  private final Tensor image;
  private final TensorScalarFunction function;
  private final RewardFunc rewardInterface;
  private final Tensor states = Tensors.empty();
  private final Set<Tensor> startStates = new HashSet<>();
  private final Set<Tensor> endStates = new HashSet<>();
  // private final StateActionMap stateActionMap = StateActionMap.empty();

  public Wireloop(Tensor image, TensorScalarFunction function, RewardFunc rewardInterface) {
    this.image = Objects.requireNonNull(image);
    this.function = function;
    this.rewardInterface = rewardInterface;
    // System.out.println(Dimensions.of(image));
    List<Integer> dims = Dimensions.of(image);
    for (int y = 0; y < dims.get(0); ++y)
      for (int x = 0; x < dims.get(1); ++x) {
        final Tensor rgba = image.get(y, x);
        if (rgba.equals(GREEN)) {
          Tensor row = Tensors.vector(x, y);
          startStates.add(row);
          states.append(row);
        } else //
        if (rgba.equals(WHITE)) {
          Tensor row = Tensors.vector(x, y);
          endStates.add(row);
          states.append(row);
        }
      }
  }

  @Override
  public Tensor states() {
    return states;
  }

  @Override
  public Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? ACTIONS_TERMINAL // list of actions {...} with only single action = {0, 0}
        : ACTIONS;
  }

  @Override
  public Scalar gamma() {
    return RealScalar.ONE;
  }

  // ---
  public Tensor move(Tensor state, Tensor action) {
    return state.add(action);
  }

  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    if (isTerminal(state))
      return RealScalar.ZERO;
    if (startStates.contains(state) && endStates.contains(next))
      return function.apply(next);
    return rewardInterface.reward(state, action, next);
  }

  @Override
  public StepRecord saSample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  // ---
  @Override // from MonteCarloInterface
  public Tensor startStates() {
    return Tensor.of(startStates.stream());
  }

  public boolean isTerminal(Tensor state) {
    return endStates.contains(state);
  }

  // ---
  public Tensor image() {
    return image.copy();
  }
}
