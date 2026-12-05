// code by jph
package ch.alpine.subfit.sat;

import java.util.concurrent.ThreadLocalRandom;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

class AttentionTaskTest {
  @ParameterizedTest
  @EnumSource
  void test(AttentionTask attentionTask) {
    int samples = 123;
    int length = 8;
    attentionTask.next(length, 6, ThreadLocalRandom.current(), samples);
    attentionTask.queryIndex(length);
  }
}
