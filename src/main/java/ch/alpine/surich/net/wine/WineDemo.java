// code by jph
package ch.alpine.surich.net.wine;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;

import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ListDiscretePlot;
import ch.alpine.bridge.math.SI;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.net.lay.NetLayer;
import ch.alpine.subare.net.mod.NetModel;
import ch.alpine.subare.net.mod.NetModels;
import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.surich.net.BaseNetDemo;
import ch.alpine.surich.net.DatasetBuilder;
import ch.alpine.surich.net.NetModelData;
import ch.alpine.surich.net.NetTrainComponent;
import ch.alpine.surich.net.NetTrainComponentSupplier;
import ch.alpine.surich.net.OptLinearChain;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.alg.Range;
import ch.alpine.tensor.red.Entrywise;
import ch.alpine.tensor.red.Mean;
import ch.alpine.tensor.sca.Round;

/** purpose of demo:
 * from all columns
 * to predict cultivar (category 0, 1, or 2) */
@ReflectionMarker
class WineDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new WineComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new WineDemo().runStandalone();
  }
}

@ReflectionMarker
class WineComponent extends NetTrainComponentSupplier {
  private final DatasetBuilder datasetBuilder = WineDataset.INSTANCE.builder;
  public final OptLinearChain optLinearChain = new OptLinearChain();

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      // assignment of random labels to points
      trainingData = new TrainingData( //
          datasetBuilder.extractRange(1, datasetBuilder.columns()), //
          datasetBuilder.single(0)); // species (one of three)
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      int d_in = datasetBuilder.columns() - 1;
      int d_out = datasetBuilder.distinctCount(0);
      NetModel netModel = //
          NetModels.softmax_argMax(optLinearChain.create(d_in, d_out));
      return new NetModelData(netModel, trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      List<Rectangle> list = rectangles(1);
      Tensor xdata = trainingData.xdata();
      Tensor ydata = trainingData.ydata();
      Tensor ypred = netLayer.forwardBatch(xdata);
      Tensor x = Range.of(0, xdata.length());
      Tensor y = Entrywise.neq().apply(ypred, ydata);
      Tensor eperc = SI.PERCENT.unitConvert(Mean.ofVector(y)).maps(Round._1);
      Show show = new Show("error " + eperc);
      show.add(ListDiscretePlot.of(x, y));
      show.render_autoIndent(graphics, list.get(0));
    };
  }
}
