package ch.alpine.surich.dql;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.io.DecimalForm;
import ch.alpine.tensor.sca.Chop;

class TenGridTest {
  @Test
  void test() {
    DiscreteQsa discreteQsa = ActionValueIteration.solve(new TenGrid(), Chop._03);
    DiscreteUtils.print(discreteQsa, DecimalForm._2);
  }
}
