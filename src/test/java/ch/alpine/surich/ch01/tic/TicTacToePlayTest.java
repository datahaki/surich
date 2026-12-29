// code by jph
package ch.alpine.surich.ch01.tic;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;

class TicTacToePlayTest {
  @Test
  void testActions() {
    TicTacToe ticTacToe = new TicTacToe();
    Tensor state = Tensors.vector(1, 1, 1, 1, 1, 1, 1, 1, 1);
    long count = TicTacToe.freePos(state).count();
    assertEquals(count, 0);
    assertEquals(ticTacToe.actions(state), Tensors.empty());
  }
}
