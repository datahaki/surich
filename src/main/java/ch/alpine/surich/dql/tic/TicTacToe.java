// code by jph
package ch.alpine.surich.dql.tic;

import java.util.stream.IntStream;

import ch.alpine.subare.api.StepRecord;
import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Array;
import ch.alpine.tensor.alg.ArrayReshape;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.num.Boole;

/** For Tic-Tac-Toe, I recommend a fully connected network with two hidden layers, each containing 32–64 neurons.
 * I'd start with a network of just 9 → 64 → 64 → 9. */
class TicTacToe implements MonteCarloInterface {
  public static class Board {
    private static final Tensor ONES = Tensors.vector(+1, +1, +1);
    private static final Tensor NEGA = Tensors.vector(-1, -1, -1);
    // ---
    final Tensor board;
    final Tensor array;

    public Board(Tensor board) {
      VectorQ.requireLength(board, 9);
      this.board = board;
      array = ArrayReshape.of(board, 3, 3);
    }

    public Tensor free() {
      return board.maps(s -> Boole.of(Scalars.isZero(s)));
    }

    public Tensor flip() {
      return board.negate();
    }

    public boolean isWon() {
      boolean done = false;
      for (int i = 0; i < 3; ++i) {
        done |= array.ref(i).equals(ONES);
        done |= array.get(Tensor.ALL, i).equals(ONES);
        done |= array.ref(i).equals(NEGA);
        done |= array.get(Tensor.ALL, i).equals(NEGA);
      }
      {
        Tensor diag = Tensors.of(array.Get(0, 0), array.Get(1, 1), array.Get(2, 2));
        done |= diag.equals(ONES);
        done |= diag.equals(NEGA);
      }
      {
        Tensor diag = Tensors.of(array.Get(2, 0), array.Get(1, 1), array.Get(0, 2));
        done |= diag.equals(ONES);
        done |= diag.equals(NEGA);
      }
      return done;
    }
  }

  @Override
  public Tensor states() {
    throw new UnsupportedOperationException();
  }

  private static final Tensor ACTIONS = Range.of(0, 9).unmodifiable();

  @Override
  public Tensor actions(Tensor state) {
    return Tensor.of(IntStream.range(0, 9) //
        .filter(i -> Scalars.isZero(state.Get(i))) //
        .mapToObj(RealScalar::of));
  }

  @Override
  public Scalar gamma() {
    return RealScalar.of(-0.99);
  }

  public Tensor move(Tensor state, Tensor action) {
    int a = ((Scalar) action).number().intValue();
    Tensor next = state.negate();
    next.set(RealScalar.of(-1), a);
    return next;
  }

  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    return Boole.of(new Board(next).isWon());
  }

  @Override
  public StepRecord saSample(Tensor state, Tensor action) {
    Tensor next = move(state, action);
    return new StepRecord(state, action, reward(state, action, next), next, isTerminal(next));
  }

  public boolean isTerminal(Tensor state) {
    return new Board(state).isWon() || actions(state).length() == 0;
  }

  @Override
  public Tensor startStates() {
    return Array.zeros(1, 9);
  }
}
