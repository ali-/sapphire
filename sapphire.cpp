#include <SDL3/SDL.h>
#include SAPPHIRE_BACKEND_HEADER
#include "core.cpp"
#include "physics.cpp"
#include "input.cpp"
#include "gui.cpp"

#if defined(SAPPHIRE_IOS_OVERLAY)
extern "C" void SapphireIOSInitialize();
extern "C" void SapphireIOSAttach(SDL_Window* window);
#endif

namespace Sapphire {
	namespace {
		bool running = true;
	}

	void Exit() {
		running = false;
	}

	static void Shutdown(SDL_GPUDevice* gpuDevice, SDL_Window* window, bool claimed = false) {
		GUI::Shutdown();
		if (gpuDevice) Graphics::Shutdown();
		Physics::Shutdown();
		Input::Shutdown();
		if (gpuDevice && window && claimed) SDL_ReleaseWindowFromGPUDevice(gpuDevice, window);
		if (gpuDevice) SDL_DestroyGPUDevice(gpuDevice);
		if (window) SDL_DestroyWindow(window);
		Audio::Shutdown();
		SDL_Quit();
	}

	int App(const char* windowTitle, Scene& scene, float targetFPS = 0.0f, SDL_WindowFlags windowFlags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_FULLSCREEN) {
		running = true;
		const bool bakeLighting = SDL_getenv("SAPPHIRE_BAKE_LIGHTING") != nullptr;
		if (bakeLighting) windowFlags = SDL_WINDOW_HIDDEN;
		if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD | SDL_INIT_AUDIO)) { SDL_Log("Could not initialize SDL: %s", SDL_GetError()); return 1; }
		if (!Audio::Initialize()) { SDL_Quit(); return 1; }

		#if defined(SAPPHIRE_IOS_OVERLAY)
		SapphireIOSInitialize();
		#endif

		Input::Initialize();
		SDL_Window *window = SDL_CreateWindow(windowTitle, Screen::width, Screen::height, windowFlags);
		if (!window) {
			Shutdown(nullptr, nullptr);
			return 1;
		}
		SDL_GetWindowSize(window, &Screen::width, &Screen::height);
		const auto& backend = Graphics::gpuBackend;
		SDL_GPUDevice *gpuDevice = SDL_CreateGPUDevice(backend.shaderFormat, SDL_GetHintBoolean("SAPPHIRE_GPU_DEBUG", false), backend.driver);
		if (!gpuDevice) {
			SDL_Log("Could not create SDL GPU device (%s): %s", backend.driver, SDL_GetError());
			Shutdown(nullptr, window);
			return 1;
		}
		const bool claimed = SDL_ClaimWindowForGPUDevice(gpuDevice, window);
		if (!claimed) {
			SDL_Log("Could not claim window for SDL GPU device (%s): %s", backend.driver, SDL_GetError());
			Shutdown(gpuDevice, window);
			return 1;
		}

		const double fixedStepValue = static_cast<double>(Time::fixedDeltaTime) * 1'000'000'000.0;
		if (!Graphics::Initialize(gpuDevice, window) || !GUI::Initialize(gpuDevice, window) || !std::isfinite(Time::fixedDeltaTime) || Time::fixedDeltaTime <= 0.0f || static_cast<long double>(fixedStepValue) > static_cast<long double>(std::numeric_limits<Uint64>::max() / 9)) {
			SDL_Log("Engine initialization failed: %s", SDL_GetError());
			Shutdown(gpuDevice, window, claimed);
			return 1;
		}

		#if defined(SAPPHIRE_IOS_OVERLAY)
		SapphireIOSAttach(window);
		#endif

		if (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS) SDL_SetWindowRelativeMouseMode(window, true);

		const float fixedStep = Time::fixedDeltaTime;
		const Uint64 fixedStepNs = std::max<Uint64>(1, static_cast<Uint64>(fixedStepValue));
		const double targetFrameValue = std::isfinite(targetFPS) && targetFPS > 0.0f ? 1'000'000'000.0 / targetFPS : 0.0;
		const Uint64 targetFrameNs = static_cast<long double>(targetFrameValue) >= static_cast<long double>(std::numeric_limits<Uint64>::max()) ? std::numeric_limits<Uint64>::max() : static_cast<Uint64>(targetFrameValue);
		Uint64 accumulator = 0;
		scene.SetAppActive(true);
		auto initializeObjects = [&] {
			for (std::size_t index = 0; index < scene.Objects().size(); ++index) {
				Object* object = scene.Objects()[index].get();
				if (object->initializedForApp || object->deleteRequested) continue;
				object->UpdateWorldTransform();
				Skeleton* skeleton = object->GetComponent<Skeleton>();
				if (skeleton) {
					skeleton->Validate();
					auto* animator = object->GetComponent<Animator>();
					if (!animator || (!animator->HasPlayback() && std::none_of(skeleton->bones.begin(), skeleton->bones.end(), [](const Bone& bone) { return bone.animated; }))) skeleton->InitializePose();
				}
				object->Initialize();
				if (object->deleteRequested) continue;
				object->initializedForApp = true;
				if (auto* body = object->GetComponent<PhysicsBody>()) body->previousPosition = object->transform.position;
			}
			scene.UpdateTransforms();
		};
		for (auto& object : scene.Objects()) object->initializedForApp = false;
		initializeObjects();
		scene.SelectFirstCamera();
		Physics::Initialize(scene);
		if (bakeLighting) {
			Graphics::BakeLighting(scene);
			running = false;
		}
		else Graphics::PrepareScene(scene);
		const Uint32 windowID = SDL_GetWindowID(window);
		Uint64 previous_time = SDL_GetTicksNS();
		while (running) {
			const Uint64 frameStart = SDL_GetTicksNS();
			Physics::MarkStale();
			Input::BeginFrame();
			GUI::BeginFrame();
			SDL_Event event;
			while (SDL_PollEvent(&event)) {
				Input::ProcessEvent(event);
				if (event.type == SDL_EVENT_WINDOW_FOCUS_GAINED && event.window.windowID == windowID) SDL_SetWindowRelativeMouseMode(window, true);
				if (event.type == SDL_EVENT_QUIT) running = false;
				if ((event.type == SDL_EVENT_WINDOW_RESIZED || event.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || event.type == SDL_EVENT_WINDOW_METAL_VIEW_RESIZED) && event.window.windowID == windowID) {
					SDL_GetWindowSize(window, &Screen::width, &Screen::height);
				}
			}
			Input::EndEvents();

			const Uint64 frame_time_ns = frameStart - previous_time;
			Time::deltaTime = static_cast<float>(frame_time_ns) / 1'000'000'000.0f;
			accumulator += std::min(frame_time_ns, fixedStepNs * 8);
			previous_time = frameStart;
			initializeObjects();
			while (accumulator >= fixedStepNs) {
				const std::size_t phaseCount = scene.Objects().size();
				for (std::size_t index = 0; index < phaseCount; ++index) {
					Object* object = scene.Objects()[index].get();
					if (object->initializedForApp && !object->deleteRequested) {
						object->UpdateWorldTransform();
						object->FixedUpdate();
					}
				}
				scene.CollectDeleted();
				Physics::Simulate(scene, fixedStep);
				scene.UpdateTransforms();
				accumulator -= fixedStepNs;
			}
			Time::interpolationAlpha = static_cast<float>(accumulator) / fixedStepNs;

			const std::size_t updateCount = scene.Objects().size();
			for (std::size_t index = 0; index < updateCount; ++index) {
				Object* object = scene.Objects()[index].get();
				if (!object->initializedForApp || object->deleteRequested) continue;
				object->UpdateWorldTransform();
				object->Update();
				if (object->deleteRequested || !object->initializedForApp) continue;
				if (auto* animator = object->GetComponent<Animator>()) animator->Update(Time::deltaTime);
				object->PrepareIK();
				object->OnAnimatorIK();
				if (object->deleteRequested || !object->initializedForApp) continue;
				object->SolveIK();
			}
			for (std::size_t index = 0; index < updateCount; ++index) {
				Object* object = scene.Objects()[index].get();
				if (!object->initializedForApp || object->deleteRequested) continue;
				object->UpdateWorldTransform();
				object->LateUpdate();
				if (object->initializedForApp && !object->deleteRequested) object->GUI();
				if (!object->deleteRequested && object->HasChildren()) object->UpdateWorldTransformSubtree();
			}
			scene.CollectDeleted();
			scene.UpdateTransforms();
			Object* listener = scene.ResolveSoundListener();
			if (!listener) scene.soundListener = nullptr;
			for (auto& object : scene.Objects()) if (auto* sound = object->GetComponent<SoundEmitter>()) sound->UpdateSound(listener);

			SDL_GPUCommandBuffer *commandBuffer = SDL_AcquireGPUCommandBuffer(gpuDevice);
			SDL_GPUTexture *swapchainTexture = nullptr;
			Uint32 swapchainWidth = 0;
			Uint32 swapchainHeight = 0;
			if (!commandBuffer) SDL_Log("Acquire frame command buffer: %s", SDL_GetError());
			else if (!SDL_WaitAndAcquireGPUSwapchainTexture(commandBuffer, window, &swapchainTexture, &swapchainWidth, &swapchainHeight)) {
				SDL_Log("Acquire swapchain texture: %s", SDL_GetError());
				SDL_CancelGPUCommandBuffer(commandBuffer);
			}
			else {
				if (swapchainTexture) {
					Graphics::Render(scene, commandBuffer, swapchainTexture, swapchainWidth, swapchainHeight);
					GUI::Render(commandBuffer, swapchainTexture, swapchainWidth, swapchainHeight);
					Graphics::ReleaseDeletedObjects(scene);
					scene.ReleaseDeleted();
				}
				Graphics::Submit(commandBuffer);
			}
			if (!swapchainTexture) SDL_Delay(10);
			else if (targetFrameNs > 0) {
				Uint64 elapsed = SDL_GetTicksNS() - frameStart;
				if (elapsed < targetFrameNs) {
					const Uint64 remaining = targetFrameNs - elapsed;
					if (remaining > 1'000'000) SDL_DelayNS(remaining - 1'000'000);
					while ((elapsed = SDL_GetTicksNS() - frameStart) < targetFrameNs) SDL_DelayNS(std::min<Uint64>(targetFrameNs - elapsed, 100'000));
				}
			}
		}
		for (auto& object : scene.Objects()) if (auto* sound = object->GetComponent<SoundEmitter>()) sound->StopSound();
		for (const auto& object : scene.RetiredObjects()) if (auto* sound = object->GetComponent<SoundEmitter>()) sound->StopSound();
		scene.SetAppActive(false);
		Shutdown(gpuDevice, window, claimed);
		return 0;
	}
}
