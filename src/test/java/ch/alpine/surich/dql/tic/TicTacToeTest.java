// code by jph
package ch.alpine.surich.dql.tic;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import ch.alpine.surich.dql.tic.TicTacToe.Board;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.ConstantArray;

class TicTacToeTest {
  @Test
  void test() {
    Board board = new Board(Tensors.vector(0, 0, 0, 0, 0, 0, 0, 0, 0));
    Tensor free = board.free();
    assertEquals(free, ConstantArray.of(RealScalar.ONE, 9));
    assertFalse(board.isWon());
  }

  @Test
  void testD() {
    Board board = new Board(Tensors.vector(1, 0, 0, 0, 1, 0, 0, 0, 1));
    Tensor free = board.free();
    assertEquals(free, Tensors.vector(0, 1, 1, 1, 0, 1, 1, 1, 0));
    assertTrue(board.isWon());
  }

  @Test
  void testTic() {
    TicTacToe ticTacToe = new TicTacToe();
    Tensor startStates = ticTacToe.startStates();
    assertEquals(startStates.length(), 1);
    Tensor first = startStates.ref(0);
    Tensor move = ticTacToe.move(first, RealScalar.of(2));
    assertFalse(ticTacToe.isTerminal(move));
    assertEquals(move, Tensors.vector(0, 0, -1, 0, 0, 0, 0, 0, 0));
    Tensor state = Tensors.vector(0, 1, 0, 0, 1, 0, 0, 1, 0);
    assertTrue(ticTacToe.isTerminal(state));
    Tensor actions = ticTacToe.actions(state);
    assertEquals(actions, Tensors.vector(0, 2, 3, 5, 6, 8));
  }
}
