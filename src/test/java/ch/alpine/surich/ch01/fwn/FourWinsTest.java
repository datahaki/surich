// code by jph
package ch.alpine.surich.ch01.fwn;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.sca.Chop;

class FourWinsTest {
  @Test
  void test() {
    FourWins fourWins = new FourWins(4, 4);
    Tensor allStates = fourWins.allStates();
    IO.println(allStates.length());
    ActionValueIteration.solve(fourWins, Chop._03);
  }
}
