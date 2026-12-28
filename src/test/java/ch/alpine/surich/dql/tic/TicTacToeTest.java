// code by jph
package ch.alpine.surich.dql.tic;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.surich.AllStatesBuilder;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.red.Tally;
import ch.alpine.tensor.sca.Chop;

class TicTacToeTest {
  @Test
  void testTic() {
    TicTacToe ticTacToe = new TicTacToe();
    Tensor startStates = ticTacToe.startStates();
    assertEquals(startStates.length(), 1);
    Tensor first = startStates.ref(0);
    Tensor actions2 = ticTacToe.actions(first);
    assertEquals(actions2, Tensors.vector(0, 1, 4));
    Tensor move = ticTacToe.move(first, RealScalar.of(4));
    assertFalse(ticTacToe.isTerminal(move));
    assertEquals(move, Tensors.vector(0, 0, 0, 0, -1, 0, 0, 0, 0));
    Tensor state = Tensors.vector(0, 1, 0, 0, 1, 0, 0, 1, 0);
    assertTrue(ticTacToe.isTerminal(state));
    Tensor actions = ticTacToe.actions(state);
    assertEquals(actions, Tensors.vector());
  }

  @Test
  void testGroup() {
    TicTacToe ticTacToe = new TicTacToe();
    Set<Tensor> set = AllStatesBuilder.stateSet(new TicTacToe());
    assertEquals(770, set.size());
    long count = set.stream().filter(ticTacToe::isTerminal).count();
    assertEquals(148, count);
    Map<Scalar, Long> map = Tally.of(set.stream().map(TicTacToe::reward));
    assertEquals(map.get(RealScalar.of(0)), 625);
    // 133 vs 12 :: win to lose
  }

  @Test
  void testAvi() {
    TicTacToe ticTacToe = new TicTacToe();
    ActionValueIteration.solve(ticTacToe, Chop._03);
  }
}
