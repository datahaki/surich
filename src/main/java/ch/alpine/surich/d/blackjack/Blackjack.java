// code by jph
package ch.alpine.surich.d.blackjack;

import java.util.List;
import java.util.concurrent.ThreadLocalRandom;

import ch.alpine.subare.api.DiscreteModel;
import ch.alpine.subare.api.SaResult;
import ch.alpine.subare.api.StepRecord;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.Throw;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.alg.Tuples;
import ch.alpine.tensor.sca.Sign;

/** Example 5.1 p.101: Blackjack
 * 
 * Reference: Widrow, Gupta, and Maitra (1973) */
public class Blackjack implements DiscreteModel {
  private static final Tensor END_WIN = Tensors.vector(1);
  private static final Tensor END_DRAW = Tensors.vector(0);
  private static final Tensor END_LOSS = Tensors.vector(-1);
  // ---
  // states are product of
  // dealer showing: 1(=A), 2, 3, 4, 5, 6, 7, 8, 9, {T, J, Q, K} - #=10
  // player sum 12, 13, ..., 21 - #=10
  // player has usable ace {0, 1}
  private final Tensor states;
  private final Tensor startStates;
  private final Tensor actions = Tensors.vector(0, 1); // stay, or hit

  public Blackjack() {
    Tensor v_ace = Tensors.vector(0, 1);
    Tensor v_player = Range.of(12, 22);
    Tensor v_dealer = Range.of(1, 11);
    states = Tuples.of(v_ace, v_player, v_dealer);
    startStates = states.copy().unmodifiable();
    // ---
    states.append(END_WIN);
    states.append(END_DRAW);
    states.append(END_LOSS);
  }

  @Override // from DiscreteModel
  public Tensor allStates() {
    return states;
  }

  @Override // from DiscreteModel
  public Tensor actions(Tensor state) {
    return isTerminal(state) //
        ? Tensors.unmodifiableEmpty()
        : actions;
  }

  @Override // from DiscountInterface
  public Scalar gamma() {
    return RealScalar.ONE;
  }

  // ---
  public Tensor move(Tensor state, Tensor action) {
    Throw.unless(!isTerminal(state));
    // player stays, the next state is terminal
    if (Scalars.isZero((Scalar) action)) { // stay
      // TODO natural: ACE+10-card
      int dealer = Scalars.intValueExact(state.Get(2));
      boolean usableAce = dealer == 1;
      if (usableAce)
        dealer += 10;
      while (dealer < 17) {
        int index = ThreadLocalRandom.current().nextInt(PlayingCard.values().length);
        PlayingCard playingCard = PlayingCard.values()[index];
        dealer += playingCard.value;
        if (21 < dealer && usableAce) {
          dealer -= 10;
          usableAce = false;
        }
      }
      if (dealer <= 21) {
        int player = state.Get(1).number().intValue();
        return Tensors.of(Sign.FUNCTION.apply(RealScalar.of(player - dealer)));
      }
      return END_WIN; // dealer goes bust
    }
    // player hits
    int player = state.Get(1).number().intValue();
    int index = ThreadLocalRandom.current().nextInt(PlayingCard.values().length);
    PlayingCard playingCard = PlayingCard.values()[index];
    player += playingCard.value;
    if (player <= 21) {
      Tensor next = state.copy();
      next.set(RealScalar.of(player), 1);
      return next;
    }
    if (state.Get(0).number().intValue() == 0) // has usable ace
      return END_LOSS;
    player -= 10;
    Tensor next = state.copy();
    next.set(RealScalar.ZERO, 0);
    next.set(RealScalar.of(player), 1);
    return next;
  }

  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    return !isTerminal(state) && isTerminal(next) //
        ? next.Get(0) // transition into terminal state
        : RealScalar.ZERO;
  }

  @Override
  public StepRecord sample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  @Override
  public List<SaResult> saResults(Tensor state, Tensor action) {
    throw new UnsupportedOperationException();
  }

  // ---
  @Override // from MonteCarloInterface
  public Tensor startStates() {
    return startStates;
  }

  public boolean isTerminal(Tensor state) {
    return state.length() == 1;
  }
}
