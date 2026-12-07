// code by jph
package ch.alpine.subfit.dict;

import java.nio.file.Path;
import java.util.List;
import java.util.function.Predicate;
import java.util.regex.Pattern;
import java.util.stream.Collectors;

import ch.alpine.bridge.dict.Dict;
import ch.alpine.bridge.dict.DictDiscovery;
import ch.alpine.tensor.ext.HomeDirectory;
import ch.alpine.tensor.ext.Integers;

enum StaticHelper {
  ;
  public static final Path ROOT = HomeDirectory.Database.resolve("freedict");
  /** letters sorted by frequency */
  public static final String PRIORITY = "ETAOINSHRDLCUMWFGYPBVKJXQZ".toLowerCase();

  /**
   * 
   * @param filter
   * @param n
   * @return unsorted word list
   */
  public static List<String> wordlist(String filter, int n) {
    Integers.requirePositive(n);
    Pattern pattern = Pattern.compile("[" + StaticHelper.PRIORITY.substring(0, n) + "]+");
    Predicate<String> predicate = pattern.asMatchPredicate();
    return DictDiscovery.of(ROOT) //
        .filter(filter) //
        .flatMap(Dict::keySet_stream) //
        .distinct() //
        .filter(predicate) //
        .collect(Collectors.toList());
  }
}
