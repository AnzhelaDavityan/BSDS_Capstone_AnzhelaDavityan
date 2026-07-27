import { Suspense, useMemo, useRef } from 'react'
import { Canvas, useLoader, useFrame } from '@react-three/fiber'
import { OrbitControls, Environment, PerspectiveCamera } from '@react-three/drei'
import { OBJLoader } from 'three/examples/jsm/loaders/OBJLoader.js'
import * as THREE from 'three'

const SKIN_TONES = {
  man: new THREE.Color(0xb07455),
  woman: new THREE.Color(0xc49278),
}

function HeadMesh({ url, gender }) {
  const obj = useLoader(OBJLoader, url)

  const processed = useMemo(() => {
    const clone = obj.clone(true)
    const mat = new THREE.MeshStandardMaterial({
      color: SKIN_TONES[gender] || SKIN_TONES.man,
      roughness: 0.78,
      metalness: 0.0,
      side: THREE.FrontSide,
    })
    clone.traverse((child) => {
      if (child.isMesh) {
        child.material = mat
        child.castShadow = true
        child.receiveShadow = true
        if (child.geometry) {
          child.geometry.computeVertexNormals()
        }
      }
    })
    return clone
  }, [obj, gender])

  return (
    <primitive
      object={processed}
      scale={1.1}
      position={[0, -0.05, 0]}
      rotation={[0, Math.PI * 0.05, 0]}
    />
  )
}

function DefaultSphere() {
  const ref = useRef()
  useFrame((_, delta) => {
    if (ref.current) ref.current.rotation.y += delta * 0.4
  })
  return (
    <mesh ref={ref} castShadow>
      <sphereGeometry args={[0.7, 48, 48]} />
      <meshStandardMaterial
        color="#2a2a3e"
        roughness={0.6}
        metalness={0.3}
        wireframe={false}
      />
    </mesh>
  )
}

function LoadingIndicator() {
  const ref = useRef()
  useFrame((_, delta) => {
    if (ref.current) {
      ref.current.rotation.y += delta * 1.5
      ref.current.rotation.x += delta * 0.8
    }
  })
  return (
    <mesh ref={ref}>
      <icosahedronGeometry args={[0.6, 1]} />
      <meshStandardMaterial
        color="#6366f1"
        roughness={0.2}
        metalness={0.6}
        wireframe
      />
    </mesh>
  )
}

function Scene({ meshUrl, gender, loading }) {
  return (
    <>
      <PerspectiveCamera makeDefault fov={35} position={[0, 0, 3.5]} />

      <ambientLight intensity={0.5} />
      <directionalLight
        position={[1.5, 2.5, 3]}
        intensity={2.0}
        castShadow
        shadow-mapSize={[2048, 2048]}
      />
      <directionalLight position={[-2, 1, 2]} intensity={0.9} color="#d0e0ff" />
      <directionalLight position={[0, 2, -2]} intensity={0.4} color="#ffd0b0" />
      <directionalLight position={[0, -1, 1]} intensity={0.25} color="#ffffff" />

      <Environment preset="studio" />

      {loading ? (
        <LoadingIndicator />
      ) : meshUrl ? (
        <Suspense fallback={<DefaultSphere />}>
          <HeadMesh url={meshUrl} gender={gender} />
        </Suspense>
      ) : (
        <DefaultSphere />
      )}

      <OrbitControls
        enablePan={false}
        minDistance={1.8}
        maxDistance={6}
        minPolarAngle={Math.PI * 0.15}
        maxPolarAngle={Math.PI * 0.85}
      />
    </>
  )
}

export default function HeadViewer({ meshUrl, gender, loading }) {
  return (
    <div className="viewer-canvas">
      <Canvas
        shadows
        gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping }}
        onCreated={({ gl }) => {
          gl.setClearColor(new THREE.Color('#08080f'))
        }}
      >
        <Scene meshUrl={meshUrl} gender={gender} loading={loading} />
      </Canvas>

      {!meshUrl && !loading && (
        <div className="viewer-placeholder">
          <div className="placeholder-icon">⬡</div>
          <div className="placeholder-text">
            Configure emotion and generate a 3D head
          </div>
        </div>
      )}

      {loading && (
        <div className="viewer-status">
          <span className="status-dot" />
          Computing expression vector...
        </div>
      )}
    </div>
  )
}
