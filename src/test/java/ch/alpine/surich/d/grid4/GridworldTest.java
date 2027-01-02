// code by jph
package ch.alpine.surich.d.grid4;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

import ch.alpine.subare.alg.ActionValueIteration;
import ch.alpine.subare.alg.Random1StepTabularQPlanning;
import ch.alpine.subare.alg.ValueIteration;
import ch.alpine.subare.math.Index;
import ch.alpine.subare.pol.StepDigest;
import ch.alpine.subare.rate.ConstantLearningRate;
import ch.alpine.subare.util.TabularSteps;
import ch.alpine.subare.val.DiscreteQsa;
import ch.alpine.subare.val.DiscreteValueFunctions;
import ch.alpine.subare.val.DiscreteVs;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Scalars;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.sca.Chop;

class GridworldTest {
  @Test
  void testVI() {
    Ch04Gridworld gridworld = new Ch04Gridworld();
    ValueIteration vi = new ValueIteration(gridworld);
    vi.untilBelow(Chop._04);
    DiscreteVs vs = vi.vs();
    // vs.print();
    assertEquals(vs.value(Tensors.vector(0, 2)), RealScalar.of(-2));
    assertEquals(vs.value(Tensors.vector(2, 1)), RealScalar.of(-3));
    assertEquals(vs.value(Tensors.vector(2, 3)), RealScalar.NEGATIVE_ONE);
    assertEquals(vs.value(Tensors.vector(3, 3)), RealScalar.of(0));
  }

  @Test
  void testAVI() {
    Ch04Gridworld gridworld = new Ch04Gridworld();
    ActionValueIteration avi = ActionValueIteration.of(gridworld);
    avi.untilBelow(Chop._04);
    // ---
    DiscreteQsa qsa = avi.qsa();
    // qsa.print();
    assertEquals(qsa.value(Tensors.vector(0, 1), Tensors.vector(0, 1)), RealScalar.of(-3));
    assertEquals(qsa.value(Tensors.vector(1, 3), Tensors.vector(-1, 0)), RealScalar.of(-4));
  }

  @Disabled
  @Test
  void testIndex() {
    Ch04Gridworld gridworld = new Ch04Gridworld();
    Index actionsIndex = Index.build(gridworld.actions(null));
    int index = actionsIndex.of(Tensors.vector(1, 0));
    assertEquals(index, 3);
  }

  @Test
  void testR1STQL() {
    Ch04Gridworld gridworld = new Ch04Gridworld();
    DiscreteQsa ref = ActionValueIteration.solve(gridworld, Chop._04);
    DiscreteQsa qsa = DiscreteQsa.build(gridworld);
    StepDigest stepDigest = //
        Random1StepTabularQPlanning.of(gridworld, qsa, ConstantLearningRate.of(RealScalar.ONE));
    Scalar error = null;
    for (int index = 0; index < 40; ++index) {
      TabularSteps.batch(gridworld, stepDigest);
      error = DiscreteValueFunctions.distance(ref, qsa);
    }
    assertTrue(Scalars.lessThan(error, RealScalar.of(3)));
  }
}
