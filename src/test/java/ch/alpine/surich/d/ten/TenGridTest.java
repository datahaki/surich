// code by jph
package ch.alpine.surich.d.ten;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteModelFunc;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.sca.Chop;

class TenGridTest {
  @Test
  void test() {
    TenGrid tenGrid = new TenGrid(8);
    DiscreteQsa discreteQsa = ActionValueIteration.solve(tenGrid, Chop._03);
    DiscreteUtils.print(discreteQsa, DecimalForm._2);
  }

  @Test
  void testModel() {
    TenGrid tenGrid = new TenGrid(8);
    DiscreteModelFunc discreteModelFunc = new DiscreteModelFunc(tenGrid, RealScalar.TWO);
    assertEquals(discreteModelFunc.get(RealScalar.ONE), Tensors.vector(2, 2));
    discreteModelFunc.merge(RealScalar.ONE, RealScalar.NEGATIVE_ONE, RealScalar.ONE::add);
    assertEquals(discreteModelFunc.get(RealScalar.ONE), Tensors.vector(3, 2));
    assertThrows(Exception.class, () -> discreteModelFunc.merge(RealScalar.ONE, RealScalar.ZERO, RealScalar.ONE::add));
    discreteModelFunc.reduce(RealScalar.ONE, Scalar::add);
  }
}
