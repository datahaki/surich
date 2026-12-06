// code by jph
package ch.alpine.subfit.sat;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.concurrent.ThreadLocalRandom;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

class AttentionTaskTest {
  @ParameterizedTest
  @EnumSource
  void test(AttentionTask attentionTask) {
    int samples = 123;
    int length = 8;
    int v = 6;
    TrainingData trainingData = attentionTask.next(length, v, ThreadLocalRandom.current(), samples);
    int index = attentionTask.queryIndex(length);
    Scalar QUERY = RealScalar.of(v - 1);
    Scalar query = trainingData.xdata().Get(0, index);
    assertEquals(QUERY, query);
    int numClasses = attentionTask.numClasses(length, v);
    switch (attentionTask) {
    case AttentionTask.COUNTING: {
      assertEquals(numClasses, length - 1);
      break;
    }
    default:
      assertEquals(numClasses, v - 1);
    }
  }
}
