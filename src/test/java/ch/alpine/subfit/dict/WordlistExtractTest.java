// code by jph
package ch.alpine.subfit.dict;

import static org.junit.jupiter.api.Assertions.assertEquals;

import org.junit.jupiter.api.Test;

class WordlistExtractTest {
  @Test
  void test() {
    int length = StaticHelper.PRIORITY.length();
    assertEquals(length, 26);
  }
}
