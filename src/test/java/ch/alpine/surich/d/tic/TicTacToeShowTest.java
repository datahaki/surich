// code by jph
package ch.alpine.surich.d.tic;

import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.analysis.DiscreteModelErrorAnalysis;
import ch.alpine.subare.analysis.MonteCarloAlgorithms;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.sca.Chop;

class TicTacToeShowTest {
  static DiscreteQsa discreteQsa;

  @BeforeAll
  static void here() {
    TicTacToe ticTacToe = new TicTacToe();
    discreteQsa = ActionValueIteration.solve(ticTacToe, Chop._03);
  }

  @Test
  void test() {
    MonteCarloAlgorithms mca = MonteCarloAlgorithms.EXPECTED_SARSA;
    TicTacToe ticTacToe = new TicTacToe();
    mca.analyseNTimes(ticTacToe, 10, discreteQsa, List.of(DiscreteModelErrorAnalysis.SQUARE_QSA), 1);
  }
}
