// code by jph
package ch.alpine.surich.ch01.tic;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.analysis.DiscreteModelErrorAnalysis;
import ch.alpine.subare.analysis.MonteCarloAlgorithms;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.surich.AllStatesBuilder;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.red.Tally;
import ch.alpine.tensor.sca.Chop;

class TicTacToeTest {
  static DiscreteQsa discreteQsa;

  @BeforeAll
  static void here() {
    TicTacToe ticTacToe = new TicTacToe();
    discreteQsa = ActionValueIteration.solve(ticTacToe, Chop._03);
  }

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
    assertEquals(769, set.size());
    long count = set.stream().filter(ticTacToe::isTerminal).count();
    assertEquals(137, count);
    Map<Scalar, Long> map = Tally.of(set.stream().map(TicTacToe::reward));
    assertEquals(map.get(RealScalar.of(0)), 635);
    IO.println(map);
    // 133 vs 12 :: win to lose
  }

  @ParameterizedTest
  @EnumSource
  void testMethod(MonteCarloAlgorithms mca) {
    TicTacToe ticTacToe = new TicTacToe();
    mca.analyseNTimes(ticTacToe, 10, discreteQsa, List.of(DiscreteModelErrorAnalysis.SQUARE_QSA), 1);
  }
}
