from main import *
app=QApplication([])
app.setStyle('Fusion')
w=Window()
w.show()
def snap():
    w.grab().toImage().scaledToWidth(1000,Qt.SmoothTransformation).save('preview.png')
    w.close()
w.probe.finished.connect(lambda:QTimer.singleShot(300,snap))
app.exec()
