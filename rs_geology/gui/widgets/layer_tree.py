# -*- coding: utf-8 -*-
"""图层管理器。"""

from PyQt5.QtWidgets import QTreeWidget, QTreeWidgetItem, QMenu, QAction, QMessageBox
from PyQt5.QtCore import pyqtSignal
import numpy as np
import logging

logger = logging.getLogger('rs_geology')


class LayerItem:
    """图层数据对象。"""
    def __init__(self, name: str, data_type: str, data=None, visible: bool = True, opacity: float = 1.0):
        self.name = name
        self.data_type = data_type  # 'rgb', 'gray', 'index', 'classification', 'vector'
        self.data = data
        self.visible = visible
        self.opacity = opacity


class LayerTree(QTreeWidget):
    layerSelected = pyqtSignal(str)
    visibilityChanged = pyqtSignal(str, bool)
    layerRemoved = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderLabel("图层")
        self.setContextMenuPolicy(3)  # Qt.CustomContextMenu
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.itemClicked.connect(self._on_item_clicked)
        self.itemChanged.connect(self._on_item_changed)
        self._layers = {}

    def _unique_name(self, name: str) -> str:
        if name not in self._layers:
            return name
        base = name
        i = 1
        while f"{base} ({i})" in self._layers:
            i += 1
        return f"{base} ({i})"

    def add_layer(self, layer_item: LayerItem):
        unique_name = self._unique_name(layer_item.name)
        layer_item.name = unique_name
        tree_item = QTreeWidgetItem(self)
        tree_item.setText(0, layer_item.name)
        tree_item.setCheckState(0, 2 if layer_item.visible else 0)
        tree_item.setData(0, 32, layer_item.name)  # UserRole
        self._layers[layer_item.name] = (tree_item, layer_item)

    def remove_layer(self, name: str):
        if name not in self._layers:
            return
        tree_item, _ = self._layers.pop(name)
        idx = self.indexOfTopLevelItem(tree_item)
        self.takeTopLevelItem(idx)
        self.layerRemoved.emit(name)

    def get_layer(self, name: str) -> LayerItem:
        return self._layers.get(name, (None, None))[1]

    def selected_layer_name(self) -> str:
        item = self.currentItem()
        if item:
            return item.data(0, 32)
        return None

    def clear_layers(self):
        self._layers.clear()
        self.clear()

    def _on_item_clicked(self, item, column):
        name = item.data(0, 32)
        self.layerSelected.emit(name)

    def _on_item_changed(self, item, column):
        name = item.data(0, 32)
        visible = item.checkState(0) == 2
        if name in self._layers:
            self._layers[name][1].visible = visible
            self.visibilityChanged.emit(name, visible)

    def _show_context_menu(self, position):
        item = self.itemAt(position)
        if item is None:
            return
        name = item.data(0, 32)
        menu = QMenu(self)
        remove_action = QAction("删除图层", self)
        remove_action.triggered.connect(lambda: self.remove_layer(name))
        menu.addAction(remove_action)
        menu.exec_(self.viewport().mapToGlobal(position))
