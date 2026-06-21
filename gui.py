from PySide6 import QtWidgets, QtCore
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSpinBox, QHBoxLayout, QWidget, QSlider, QLabel, QVBoxLayout, QFrame, QGroupBox, \
    QRadioButton, QApplication
import numpy as np
from pyvistaqt import QtInteractor

from data_for_atoms import NEUTRONS
from functions_for_psi import Orbital
from graphics import Renderer

pi = np.pi          # Число Пи
eps0 = (4*pi)**-1  # Электрическая постоянная (диэлектрическая проницаемость вакуума)
e = 1               # Элементарный заряд
hbar = 1            # Приведённая постоянная Планка (h / 2pi)
m_e = 1             # Масса покоя электрона
m_p = 1.007276466621        # Масса покоя протона
m_n = 1.00866491595      # Масса покоя нейтрона

num_of_element = 1
M = num_of_element * m_p + NEUTRONS[num_of_element] * m_n
mu = m_e * M / (m_e + M)
lambda_no_n = mu * num_of_element * 1 # e**2/(4 * pi * eps0 * hbar**2) = 1


class MyWidget(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.update_button = QtWidgets.QPushButton("Render")

        self.phys_chem = QGroupBox()
        self.choice1 = QVBoxLayout(self.phys_chem)

        self.phys = QRadioButton('Physics')
        self.chem = QRadioButton('Chemistry')

        self.choice1.addWidget(self.phys)
        self.choice1.addWidget(self.chem)

        self.projection = QGroupBox()
        self.choice2 = QHBoxLayout(self.projection)

        self.x_ax = QRadioButton('X axis')
        self.y_ax = QRadioButton('Y axis')

        self.choice2.addWidget(self.x_ax)
        self.choice2.addWidget(self.y_ax)

        self.phys.setChecked(True)
        self.x_ax.setChecked(True)
        self.projection.setEnabled(False)

        self.n = QSpinBox()
        self.l = QSpinBox()
        self.m = QSpinBox()

        self.quality = QSpinBox()

        self.isosurface_text = QLabel('Isosurface: 12%')

        self.isosurface = QSlider(Qt.Orientation.Horizontal)
        self.isosurface.setRange(1, 90)
        self.isosurface.setValue(12)

        self.n.setRange(1, 50)
        self.l.setRange(0, 0)
        self.m.setRange(0, 0)

        self.n.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.l.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.m.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)

        self.n.setFixedWidth(40)
        self.l.setFixedWidth(40)
        self.m.setFixedWidth(40)

        self.quality.setRange(20, 300)
        self.quality.setValue(50)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)
        self.left_panel = QFrame()
        self.q_num_layout = QHBoxLayout()
        self.plotter = QtInteractor()

        self.left_panel.setFixedWidth(200)
        self.layout = QVBoxLayout(self.left_panel)

        self.q_num_layout.addWidget(QLabel('n', margin=0))
        self.q_num_layout.addWidget(self.n)
        self.q_num_layout.addWidget(QLabel('l', margin=0))
        self.q_num_layout.addWidget(self.l)
        self.q_num_layout.addWidget(QLabel('m', margin=0))
        self.q_num_layout.addWidget(self.m)

        self.q_num_layout.addStretch()

        self.layout.addLayout(self.q_num_layout, stretch=1)

        self.layout.addWidget(QLabel('Render quality'))
        self.layout.addWidget(self.quality)

        self.layout.addWidget(self.isosurface_text)
        self.layout.addWidget(self.isosurface)

        self.isosurface.valueChanged.connect(self.isos)

        self.layout.addWidget(self.phys_chem)
        self.layout.addWidget(self.projection)

        self.layout.addWidget(self.update_button)

        self.update_button.clicked.connect(self.call_orbital)

        self.n.valueChanged.connect(self.change_l)
        self.l.valueChanged.connect(self.change_m)

        self.chem.toggled.connect(self.projection.setEnabled)

        self.layout.addStretch()

        self.main_layout.addWidget(self.left_panel, stretch=1)

        self.main_layout.addWidget(self.plotter.interactor, stretch=4)

    @QtCore.Slot()
    def change_l(self):
        self.l.setRange(0, self.n.value()-1)

    @QtCore.Slot()
    def change_m(self):
        self.m.setRange(-self.l.value(), self.l.value())

    @QtCore.Slot()
    def isos(self):
        self.isosurface_text.setText(f'Isosurface: {self.isosurface.value()}%')

    @QtCore.Slot()
    def call_orbital(self):
        self.update_button.setText('Processing...')
        self.update_button.setEnabled(False)
        QApplication.processEvents()

        self.plotter.clear()
        self.plotter.enable_lightkit()
        n = self.n.value()
        l = self.l.value()
        m = self.m.value()

        limit = 4 * n ** 2 + 15
        quality = self.quality.value()

        isosurf = self.isosurface.value()

        dx = 2 * limit / quality
        coords = np.linspace(-limit, limit, quality + 1)

        opacity = 0.7 if self.l.value() == 0 else 1.0

        x, y, z = np.meshgrid(coords, coords, coords, indexing='ij')

        r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        theta = np.arccos(z / (r + 1e-300))
        phi = np.arctan2(y, x)

        orbital = Orbital(r, theta, phi, n, l, m, lambda_no_n, dx)
        renderer = Renderer(dx, self.plotter, isosurf, limit)
        psi = orbital.psi_func()

        if self.phys.isChecked():
            renderer.add_physics(psi, opacity)
        else:
            if m:
                if self.y_ax.isChecked():
                    renderer.add_chemistry(psi, True, opacity)
                else:
                    renderer.add_chemistry(psi, False, opacity)
            else:
                renderer.add_chemistry(psi, False, opacity)

        self.update_button.setText('Render')
        self.update_button.setEnabled(True)
        QApplication.processEvents()
