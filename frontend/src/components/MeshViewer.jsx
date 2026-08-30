import React, { Suspense, useEffect, useState } from 'react'
import { Canvas, useLoader } from '@react-three/fiber'
import { OrbitControls, Center, Bounds, Html } from '@react-three/drei'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader'
import * as THREE from 'three'
import { downloadFile } from '../lib/download.js'
import FigureCapture from './FigureCapture.jsx'

function Model({ url, wireframe, color }) {
  const obj = useLoader(OBJLoader, url)

  const scene = React.useMemo(() => {
    const clone = obj.clone(true)
    clone.traverse((child) => {
      if (child.isMesh) {
        child.material = new THREE.MeshStandardMaterial({
          color,
          metalness: 0.1,
          roughness: 0.65,
          wireframe,
          flatShading: false,
          side: THREE.DoubleSide,
        })
        child.geometry.computeVertexNormals()
      }
    })
    return clone
  }, [obj, wireframe, color])

  return (
    <Bounds fit clip observe margin={1.1}>
      <Center>
        <primitive object={scene} />
      </Center>
    </Bounds>
  )
}

function Loader() {
  return (
    <Html center>
      <div className="viewer-loading">Loading mesh…</div>
    </Html>
  )
}

export default function MeshViewer({ url, label, color = '#2563eb', downloadName }) {
  const [wireframe, setWireframe] = useState(false)
  const [key, setKey] = useState(0)
  const [glCanvas, setGlCanvas] = useState(null)

  // Force a fresh canvas/model when the URL changes.
  useEffect(() => { setKey((k) => k + 1); setGlCanvas(null) }, [url])

  // Grabs the real WebGL <canvas> element so "Save figure" can read its pixels
  // directly (canvas.toDataURL) instead of re-rendering the scene separately.
  // preserveDrawingBuffer is required or the backbuffer is cleared before we
  // get a chance to read it.
  function captureViewport() {
    if (!glCanvas) return Promise.resolve(null)
    try {
      return Promise.resolve(glCanvas.toDataURL('image/png'))
    } catch {
      return Promise.resolve(null)   // tainted canvas (cross-origin texture) — nothing we can do
    }
  }

  return (
    <div className="viewer">
      <div className="viewer-head">
        <span className="viewer-label">{label}</span>
        <div className="viewer-head-actions">
          {url && (
            <button
              className="chip"
              onClick={() => downloadFile(url, downloadName || 'mesh.obj')}
              title="Download this mesh as an .obj file"
            >
              Save
            </button>
          )}
          <button
            className={`chip ${wireframe ? 'chip-on' : ''}`}
            onClick={() => setWireframe((w) => !w)}
          >
            {wireframe ? 'Solid' : 'Wireframe'}
          </button>
          {url && glCanvas && (
            <FigureCapture getImage={captureViewport} buttonLabel="Save figure" />
          )}
        </div>
      </div>
      <div className="viewer-canvas">
        {url ? (
          <Canvas
            key={key}
            camera={{ position: [0, 0, 3], fov: 45 }}
            dpr={[1, 2]}
            gl={{ preserveDrawingBuffer: true }}
            onCreated={(state) => setGlCanvas(state.gl.domElement)}
          >
            <color attach="background" args={['#eef2f7']} />
            <ambientLight intensity={0.75} />
            <directionalLight position={[3, 4, 5]} intensity={1.0} />
            <directionalLight position={[-4, -2, -3]} intensity={0.35} />
            <Suspense fallback={<Loader />}>
              <Model url={url} wireframe={wireframe} color={color} />
            </Suspense>
            <OrbitControls enableDamping makeDefault />
          </Canvas>
        ) : (
          <div className="viewer-loading">No mesh</div>
        )}
      </div>
    </div>
  )
}
