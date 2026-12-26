// code by jph
package ch.alpine.surich.dql.tic;

import ch.alpine.subare.mod.MonteCarloInterface;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ArrayReshape;
import ch.alpine.tensor.alg.Tuples;
import ch.alpine.tensor.alg.VectorQ;
import ch.alpine.tensor.num.Boole;

/** For Tic-Tac-Toe, I recommend a fully connected network with two hidden layers, each containing 32–64 neurons.
 * I'd start with a network of just 9 → 64 → 64 → 9. */
class TicTacToe implements MonteCarloInterface {
  public static class Board {
    public static final Tensor ONES = Tensors.vector(1, 1, 1);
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

    public boolean isTerminal() {
      boolean done = false;
      for (int i = 0; i < 3; ++i) {
        done |= array.ref(i).equals(ONES);
        done |= array.get(Tensor.ALL, i).equals(ONES);
      }
      done |= Tensors.of(array.Get(0, 0), array.Get(1, 1), array.Get(2, 2)).equals(ONES);
      done |= Tensors.of(array.Get(2, 0), array.Get(1, 1), array.Get(0, 2)).equals(ONES);
      return done;
    }
  }

  @Override
  public Tensor states() {
    throw new UnsupportedOperationException();
  }

  @Override
  public Tensor actions(Tensor state) {
    return Tuples.of(Tensors.vector(-1, 0, 1), 2);
  }

  @Override
  public Scalar gamma() {
    // TODO Auto-generated method stub
    return null;
  }

  @Override
  public Tensor move(Tensor state, Tensor action) {
    // TODO Auto-generated method stub
    return null;
  }

  @Override
  public Scalar reward(Tensor state, Tensor action, Tensor next) {
    // TODO Auto-generated method stub
    return null;
  }

  @Override
  public boolean isTerminal(Tensor state) {
    // TODO Auto-generated method stub
    return false;
  }

  @Override
  public Tensor startStates() {
    // TODO Auto-generated method stub
    return null;
  }

  static void main() {
  }
}
