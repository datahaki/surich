// code by jph
package ch.alpine.surich.d.nim;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.tensor.sca.Chop;

class NimModelTest {
  @Test
  void test() {
    NimModel nimModel = new NimModel(3, 5);
    ActionValueIteration.solve(nimModel, Chop._03);
  }
}
