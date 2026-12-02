// code by jph
package ch.alpine.surich.net.img;

import java.awt.Graphics;
import java.awt.Rectangle;
import java.util.List;
import java.util.stream.Collectors;

import ch.alpine.bridge.awt.VerticalTextDrawer;
import ch.alpine.bridge.fig.GraphicsGrid;
import ch.alpine.bridge.fig.Show;
import ch.alpine.bridge.fig.plt.ImagePlot;
import ch.alpine.bridge.fig.plt.MatrixPlot;
import ch.alpine.bridge.ref.ann.ReflectionMarker;
import ch.alpine.subare.net.lay.ConvolutionLayer;
import ch.alpine.subare.net.lay.NetLayer;
import ch.alpine.subare.net.lay.NetLayers;
import ch.alpine.subare.net.mod.NetModel;
import ch.alpine.subare.net.reg.L2Regularization;
import ch.alpine.subare.net.run.TrainingData;
import ch.alpine.surich.net.BaseNetDemo;
import ch.alpine.surich.net.ErrorType;
import ch.alpine.surich.net.NetModelData;
import ch.alpine.surich.net.NetTrainComponent;
import ch.alpine.surich.net.NetTrainComponentSupplier;
import ch.alpine.tensor.Rational;
import ch.alpine.tensor.RealScalar;
import ch.alpine.tensor.Scalar;
import ch.alpine.tensor.Slash;
import ch.alpine.tensor.Tensor;
import ch.alpine.tensor.Tensors;
import ch.alpine.tensor.alg.Dimensions;
import ch.alpine.tensor.alg.Drop;
import ch.alpine.tensor.alg.Subdivide;
import ch.alpine.tensor.fft.ListCorrelate;
import ch.alpine.tensor.io.ImageFormat;
import ch.alpine.tensor.nrm.NormalizeTotal;
import ch.alpine.tensor.sca.Clips;
import ch.alpine.tensor.sca.Round;
import ch.alpine.tensor.sca.win.WindowFunctions;

@ReflectionMarker
class ImageConv1Demo extends BaseNetDemo {
  // parameters of supplier are introduced to the gui
  public final NetTrainComponentSupplier supplier = new ImageConv1Component();

  @Override
  protected NetTrainComponentSupplier supplier() {
    return supplier;
  }

  static void main() {
    new ImageConv1Demo().runStandalone();
  }
}

@ReflectionMarker
class ImageConv1Component extends NetTrainComponentSupplier {
  public GrayscaleImage imageName = GrayscaleImage.ma;
  public WindowFunctions wf = WindowFunctions.DIRICHLET;
  public Integer blur_width = 5;
  public Integer kernelSize = 3;
  public final Integer d_in = 1;
  public final Integer d_out = 1;
  public Scalar l2 = RealScalar.of(0.001);
  public ErrorType errorType = ErrorType._SquaredErrorLoss;
  public Boolean clip_xFF = false;

  @Override
  public NetTrainComponent get() {
    return new InnerComponent();
  }

  class InnerComponent extends NetTrainComponent {
    final TrainingData trainingData;

    public InnerComponent() {
      super(seed);
      final Tensor image = imageName.load_unitize();
      Tensor mask = NormalizeTotal.FUNCTION.apply( //
          Subdivide.intermediate_increasing(Clips.absolute(Rational.HALF), blur_width).maps(wf.get()));
      Tensor xdata = Slash.of(image, v -> ListCorrelate.of(mask, v)).maps(Tensors::of);
      Tensor ydata = Slash.of(image, v -> Drop.H__T.of(v, mask.length() - 1 + kernelSize - 1));
      ConvolutionLayer convolutionLayer = new ConvolutionLayer(kernelSize, d_in);
      NetLayers.initialize(convolutionLayer);
      convolutionLayer.forwardBatch(xdata).subtract(ydata);
      trainingData = new TrainingData(xdata, ydata);
    }

    @Override
    public NetModelData createNetModelDataBatch() {
      ConvolutionLayer convolutionLayer = new ConvolutionLayer(kernelSize, d_in);
      convolutionLayer.netRegularization = L2Regularization.of(l2);
      NetModel netModel = new NetModel(convolutionLayer, errorType.lossFunction);
      return new NetModelData(netModel, trainingData);
    }

    @Override
    protected void paintComponent(Graphics graphics, NetModel netModel) {
      NetLayer netLayer = netModel.netLayer();
      Rectangle rectangle = rectangles(1).get(0);
      {
        Tensor allP = NetLayers.parameters(netLayer).findFirst().orElseThrow().maps(Round._3);
        List<String> list2 = allP //
            .stream() //
            .map(Object::toString) //
            .collect(Collectors.toList());
        list2.add(0, "Kernel " + Dimensions.of(allP));
        VerticalTextDrawer.draw(graphics, list2, rectangle, 14f);
      }
      int indent = 100;
      rectangle.x += indent;
      rectangle.width -= indent + 100;
      List<Rectangle> list = GraphicsGrid.row(3, rectangle);
      {
        Show show = new Show("horz. blurred image");
        Tensor image = trainingData.xdata().get(Tensor.ALL, Tensor.ALL, 0);
        show.add(ImagePlot.of(ImageFormat.of(image.multiply(GrayscaleImage.xFF))));
        show.render_autoIndent(graphics, list.get(0));
      }
      final Tensor pdata = netLayer.forwardBatch(trainingData.xdata());
      final Tensor image = pdata;
      {
        Show show = new Show("network output");
        Tensor preim = image;
        if (clip_xFF)
          preim = preim.maps(Clips.unit());
        show.add(ImagePlot.of(ImageFormat.of(preim.multiply(GrayscaleImage.xFF))));
        show.render_autoIndent(graphics, list.get(1));
      }
      {
        Show show = new Show("error");
        Tensor preim = image.subtract(trainingData.ydata());
        show.add(MatrixPlot.of(preim, true));
        show.render_autoIndent(graphics, list.get(2));
      }
    };
  }
}
