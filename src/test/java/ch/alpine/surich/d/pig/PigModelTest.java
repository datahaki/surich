// code by jph
package ch.alpine.surich.d.pig;

import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.util.DiscreteUtils;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.sca.Chop;

class PigModelTest {
  @Test
  void test() {
    PigModel pigModel = new PigModel(Rational.of(2, 3));
    DiscreteQsa discreteQsa = ActionValueIteration.solve(pigModel, Chop._05);
    DiscreteUtils.print(discreteQsa);
  }
}
