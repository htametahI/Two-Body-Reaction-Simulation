#include "tigbgo.hh"
#include "analysis.hh"
#include "construction.hh"
#include "event.hh"
#include "mode.hh"
#include "reconstruction.hh"
#include "G4AnalysisManager.hh"
#include "G4Event.hh"
#include "G4ParticleDefinition.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4StepPoint.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include <algorithm>
#include <stdexcept>

TigBGO::TigBGO(const G4String &name, const std::vector<std::pair<G4LogicalVolume*, G4int>> &volumes)
  : G4VSensitiveDetector(name) {
    for (const auto &lv : volumes) if (lv.first) fCloverOf[lv.first] = lv.second;
}

void TigBGO::Initialize(G4HCofThisEvent *) { fHits.clear(); }

G4bool TigBGO::ProcessHits(G4Step *step, G4TouchableHistory *) {
  const auto edep = step->GetTotalEnergyDeposit();
  if(edep <= 0.0) return false;

  const auto *pre = step->GetPreStepPoint();
  const auto *lv = pre->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
  const auto it = fCloverOf.find(lv);
  if (it == fCloverOf.end()) return false;

  auto &hit = fHits[it->second];
  hit.edep += edep;
  const G4double t = 0.5 * (pre->GetGlobalTime() + step->GetPostStepPoint()->GetGlobalTime());
  hit.tFirst = std::min(hit.tFirst, t); // min is order independent (Geant4 doesnt track chronologically)

  return true;
}

void TigBGO::EndOfEvent(G4HCofThisEvent *){
  if ((gSimulationMode != SimulationMode::Reaction) && 
  (gSimulationMode != SimulationMode::Source)) return;

  const auto *event = G4RunManager::GetRunManager()->GetCurrentEvent();
  auto *man = G4AnalysisManager::Instance();
  const auto &b = Analysis::Get().bgo;

  // detNum offset in DetectorConstruction::Construct() already handled when getting the  
  // BGO logical volumes in DetectorConstruction::AddDetectionSystemGriffinBack
  for (const auto &[detNum, hit] : fHits){
    man->FillNtupleIColumn(b.id, b.eventID, event->GetEventID());
    man->FillNtupleIColumn(b.id, b.detNum, detNum); 
    man->FillNtupleDColumn(b.id, b.depositedEnergy, hit.edep / MeV);
    man->FillNtupleDColumn(b.id, b.time, hit.tFirst / ns);
    man->AddNtupleRow(b.id);
  }


}
