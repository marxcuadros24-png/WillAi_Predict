from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import PrediccionViewSet, ModeloPredictivoViewSet, SimulacionPropagacionViewSet, HuaycoViewSet

router = DefaultRouter()
router.register(r'predicciones', PrediccionViewSet, basename='prediccion')
router.register(r'modelos', ModeloPredictivoViewSet, basename='modelo')
router.register(r'simulaciones', SimulacionPropagacionViewSet, basename='simulacion')
router.register(r'huaycos', HuaycoViewSet, basename='huayco')

urlpatterns = [
    path('', include(router.urls)),
]
