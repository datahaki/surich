// code by jph
package ch.alpine.subfit.sat;

import java.util.Random;

import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

class AttentionDataTest {
  @ParameterizedTest
  @EnumSource
  void test(AttentionTask attentionData) {
    attentionData.next(10, 8, new Random(3), 100);
  }
}
