// code by jph
package ch.alpine.subfit.dict;

import java.util.List;
import java.util.function.Predicate;
import java.util.regex.Pattern;
import java.util.stream.IntStream;

import ch.alpine.bridge.dict.Dict;
import ch.alpine.bridge.dict.DictDiscovery;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.ShowManipulate;
import ch.alpine.bridge.fig.plt.BarChart;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.ext.Integers;

@ReflectionMarker
class WordlistExtract extends ShowManipulate {
  /** letters sorted by frequency */
  public static final String PRIORITY = "ETAOINSHRDLCUMWFGYPBVKJXQZ".toLowerCase();

  public static List<String> of(int n) {
    Integers.requirePositive(n);
    Pattern pattern = Pattern.compile("[" + PRIORITY.substring(0, n) + "]+");
    Predicate<String> predicate = pattern.asMatchPredicate();
    return DictDiscovery.of(StaticHelper.ROOT) //
        .filter("eng-") //
        .flatMap(Dict::keySet_stream) //
        .distinct() //
        .filter(predicate) //
        .sorted() //
        .toList();
  }

  private final Tensor series;

  public WordlistExtract() {
    series = Tensors.of(Tensor.of(IntStream.range(0, PRIORITY.length()) //
        .map(i -> of(i + 1).size()) //
        .mapToObj(RealScalar::of)));
  }

  @Override
  protected Show getShow() {
    Show show = new Show();
    show.add(BarChart.of(series));
    return show;
  }

  static void main() {
    new WordlistExtract().runStandalone();
    List<Dict> list2 = DictDiscovery.of(StaticHelper.ROOT) //
        .filter("eng-").toList();
    IO.println(list2);
    int n = 8;
    List<String> list = of(n);
    // Path path = HomeDirectory.Database.resolve("wordlist_en.txt");
    IO.println(list.size());
    // list.forEach(IO::println);
  }
}
