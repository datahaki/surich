// code by jph
package ch.alpine.subfit.red;

import java.awt.Graphics;

import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subfit.BaseNetDemo;
import ch.alpine.subfit.DatasetBuilder;
import ch.alpine.subfit.NetModelData;
import ch.alpine.subfit.NetTrainComponent;
import ch.alpine.subfit.NetTrainComponentSupplier;
import ch.alpine.subfit.OptLinearChain;
import ch.alpine.subfit.pen.GaussianKernel;
import ch.alpine.subnet.lay.NetLayer;
import ch.alpine.subnet.mod.NetModel;
import ch.alpine.subnet.mod.NetModels;
import ch.alpine.subnet.run.TrainingData;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;

/** purpose of demo:
 * from all columns
 * to predict cultivar (category 0, 1, or 2) */
@ReflectionMarker
class RedWineDemo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new RedWineComponent();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new RedWineDemo().runStandalone();
  }
}

@ReflectionMarker
class RedWineComponent extends NetTrainComponentSupplier {
  private final DatasetBuilder datasetBuilder = RedDataset.INSTANCE.builder;
  public final OptLinearChain optLinearChain = new OptLinearChain();
  public Scalar sigma = RealScalar.ONE;

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      int d_out = RedDataset.QUALITY_NUMEL;
      GaussianKernel gaussianKernel = new GaussianKernel(d_out, sigma);
      // assignment of random labels to points
      trainingData = new TrainingData( //
          datasetBuilder.extractRange(0, RedDataset.QUALITY_INDEX), //
          datasetBuilder.single(RedDataset.QUALITY_INDEX).maps(gaussianKernel)); // quality 0,1,...10
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      int d_in = datasetBuilder.columns() - 1;
      int d_out = RedDataset.QUALITY_NUMEL;
      NetModel netModel = NetModels.softTarget(optLinearChain.create(d_in, d_out));
      return new NetModelData(netModel, () -> trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      // List<Rectangle> list = rectangles(1);
      // Tensor xdata = trainingData.xdata();
      // Tensor ydata = trainingData.ydata();
      // Tensor ypred = netLayer.forwardBatch(xdata);
      // Tensor x = Range.of(0, xdata.length());
      // Tensor y = Entrywise.neq().apply(ypred, ydata);
      // Tensor eperc = SI.PERCENT.unitConvert(Mean.ofVector(y)).maps(Round._1);
      // Show show = new Show("error " + eperc);
      // show.add(ListDiscretePlot.of(x, y));
      // show.render_autoIndent(graphics, list.get(0));
    };
  }
}
