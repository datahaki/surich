// code by jph
package ch.alpine.surich.dql.ten;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.sca.Chop;

class TenGridTest {
  @Test
  void test() {
    DiscreteQsa discreteQsa = ActionValueIteration.solve(new TenGrid(8), Chop._03);
    DiscreteUtils.print(discreteQsa, DecimalForm._2);
  }
}
