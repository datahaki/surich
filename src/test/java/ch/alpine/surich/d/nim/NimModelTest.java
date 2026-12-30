// code by jph
package ch.alpine.surich.d.nim;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.sca.Chop;

class NimModelTest {
  @Test
  void test() {
    NimModel nimModel = new NimModel(Tensors.vector(1, 2, 3, 4));
    ActionValueIteration.solve(nimModel, Chop._03);
  }
}
